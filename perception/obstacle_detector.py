"""LiDAR 스캔 기반 장애물 인식 및 안전 여유 검사 모듈.

기존 cmpc_berlin_tt.py의 _perceive, _boxes, _mem_clear, _view_of, _body_clr,
_plan_clear, _fwd_clear 로직을 분리하고, 비공개 센서 노이즈 대응용 스캔 필터링 기능을 추가했다.
"""
import math
import numpy as np

from common.numba_kernels import _boxes_k, _carve_k, _cluster_k, _hits_k, _merge_k
from common.vehicle_params import ANG_INC, ANG_MIN, BODY_PTS, FRONT_PTS, WB, wrap_angle


class ObstacleDetector:
    def __init__(self, track, obs_edt: float = 0.09, r_max: float = 9.0, link: float = 0.22,
                 carve: bool = True, obs_pad_s: float = 0.06, obs_pad_d: float = 0.02,
                 ds: float = 0.2, n_stations: int = 40,
                 creep_m_obs: float = 0.04, creep_m_wall: float = 0.03,
                 scan_median_win: int = 0):
        self.track = track
        self.obs_edt = obs_edt
        self.r_max = r_max
        self.link = link
        self.carve = carve
        self.obs_pad_s = obs_pad_s
        self.obs_pad_d = obs_pad_d
        self.ds = ds
        self.n_stations = n_stations
        self.creep_m_obs = creep_m_obs
        self.creep_m_wall = creep_m_wall
        self.scan_median_win = int(scan_median_win)

        ang = ANG_MIN + ANG_INC * np.arange(1080)
        self.ca, self.sa = np.cos(ang), np.sin(ang)

        # Numba 커널 워밍업
        t = self.track
        _hits_k(np.ones(1080), 0.0, 0.0, 1.0, 0.0, self.ca, self.sa, 9.0, t.ox, t.oy, t.res, t.W, t.H,
                t.edt, 0.09, t.mres, t.MW)
        c1 = np.ones(1, dtype=np.int64)
        _merge_k(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16), *(np.zeros(0, dtype=np.float32),) * 4,
                 np.zeros(0, dtype=np.bool_), c1, t.cell_x, t.cell_y, t.cell_s, t.cell_d, t.cell_ok)
        _carve_k(np.ones(1, dtype=np.int16), np.ones(1, dtype=np.float32), c1 * 500, np.ones(1080))
        z32 = np.zeros(2, dtype=np.float32)
        for ok_ in (np.ones(2, dtype=np.bool_), np.zeros(2, dtype=np.bool_)):
            _boxes_k(np.array([0, 1]), ok_, z32, z32, z32, z32, t.MW, t.W, 0.0, float(t.L), 9.0, 0.22)
        _cluster_k(np.zeros(3), np.zeros(3), 0.1)

        self.reset()

    def reset(self):
        self.mem_clear()
        self.blind_until = -1.0
        self.view = None

    def mem_clear(self):
        self.active = np.zeros(0, dtype=np.int64)
        self.act_mem = np.zeros(0, dtype=np.int16)
        self.act_x, self.act_y, self.act_s, self.act_d = (np.zeros(0, dtype=np.float32) for _ in range(4))
        self.act_ok = np.zeros(0, dtype=np.bool_)

    def filter_scan_noise(self, scan: np.ndarray) -> np.ndarray:
        """스캔의 -inf 정규화 및 선택적 스파이크 노이즈 억제 필터 (Perception 개선)."""
        if np.isneginf(scan).any():
            scan = np.where(np.isneginf(scan), 0.0, scan)
        if self.scan_median_win >= 3:
            # 3-point median으로 단독 이상치(salt-and-pepper 노이즈)만 제거
            s_pad = np.pad(scan, 1, mode='edge')
            stacked = np.stack([s_pad[:-2], s_pad[1:-1], s_pad[2:]], axis=0)
            valid = np.isfinite(stacked).all(axis=0)
            med = np.median(stacked, axis=0)
            scan = np.where(valid, med, scan)
        return scan

    def _view_of(self, lx: float, ly: float, yaw: float):
        dx = self.act_x - lx
        dy = self.act_y - ly
        rng = np.hypot(dx, dy)
        brg = wrap_angle(np.arctan2(dy, dx) - yaw)
        return rng, brg, np.rint((brg - ANG_MIN) / ANG_INC).astype(np.int64)

    def perceive(self, scan: np.ndarray, lx: float, ly: float, yaw: float, t: float):
        """지도 거리변환(EDT) 기반 장애물 셀 추출 및 자유 공간 Ray Carving."""
        tr = self.track
        cy, sy = math.cos(yaw), math.sin(yaw)
        # 현재 스캔과 LiDAR 자세 (plan_clear의 근거리 실측 여유 계산용)
        self.view = (np.asarray(scan, dtype=np.float64), float(lx), float(ly), float(yaw)) if t >= self.blind_until else None
        if t >= self.blind_until:
            cells = _hits_k(scan, float(lx), float(ly), cy, sy, self.ca, self.sa, float(self.r_max),
                            tr.ox, tr.oy, tr.res, tr.W, tr.H, tr.edt, float(self.obs_edt), tr.mres, tr.MW)
            if cells.size:
                (self.active, self.act_mem, self.act_x, self.act_y, self.act_s, self.act_d,
                 self.act_ok) = _merge_k(self.active, self.act_mem, self.act_x, self.act_y, self.act_s, self.act_d,
                                         self.act_ok, cells, tr.cell_x, tr.cell_y, tr.cell_s, tr.cell_d, tr.cell_ok)
        if self.active.size == 0 or not self.carve:
            return
        view = self._view_of(lx, ly, yaw)
        keep = _carve_k(self.act_mem, view[0], view[2], scan)
        if not keep.all():
            for nm in ('active', 'act_mem', 'act_x', 'act_y', 'act_s', 'act_d', 'act_ok'):
                setattr(self, nm, getattr(self, nm)[keep])

    def extract_boxes(self, s_car: float):
        """기억된 장애물 셀을 군집화하여 크기 가정 없는 순수 측정 기반 Frenet 박스로 반환."""
        if self.active.size == 0:
            return []
        tr = self.track
        rmin, rmax, dmin, dmax = _boxes_k(
            self.active, self.act_ok, self.act_s, self.act_x, self.act_y, self.act_d,
            tr.MW, tr.W, float(s_car), float(tr.L), float(self.n_stations * self.ds + 1.0), float(self.link),
        )
        out = []
        half = tr.mres / 2
        s32 = np.float32(s_car)
        for c in range(rmin.shape[0]):
            s_lo, s_hi = float(rmin[c] + s32) - half, float(rmax[c] + s32) + half
            d_lo, d_hi = float(dmin[c]) - half, float(dmax[c]) + half
            s_hi = max(s_hi, s_lo + self.ds)
            out.append([s_lo - self.obs_pad_s, s_hi + self.obs_pad_s, d_lo - self.obs_pad_d, d_hi + self.obs_pad_d])
        out.sort(key=lambda b: b[0])
        return out

    def body_clearance(self, x: float, y: float, yaw: float, dl: float, dist: float):
        sb = dist
        yw = yaw - sb * math.tan(dl) / WB
        ym = 0.5 * (yaw + yw)
        cx, cy = x - sb * math.cos(ym), y - sb * math.sin(ym)
        c, s_ = math.cos(yw), math.sin(yw)
        P = np.array([(cx + lx_ * c - ly_ * s_, cy + lx_ * s_ + ly_ * c) for lx_, ly_ in BODY_PTS])
        cw = float(np.min(self.track.clearance(P[:, 0], P[:, 1])))
        co = math.inf
        if self.active.size:
            dx = self.act_x[:, None] - P[None, :, 0]
            dy = self.act_y[:, None] - P[None, :, 1]
            co = math.sqrt(float(np.min(dx * dx + dy * dy)))
        return cw, co

    def plan_clear(self, plan: dict, dist: float, shift: float, m_obs: float = None, relax: bool = True) -> bool:
        st, Xs, cum = plan['st'], plan['Xs'], plan['cum']
        if cum.size == 0 or st.size == 0 or Xs.shape[0] == 0:
            return False
        s_rel = st - st[0]
        if shift > float(s_rel[-1]) + 1e-6:
            return False
        c0 = float(np.interp(shift, s_rel, cum)) if shift > 0.0 else float(cum[0])
        c1 = c0 + max(float(dist), 0.0)
        # 요청 검사 구간이 남은 계획 길이를 넘어가면 확인 불가(UNKNOWN -> False)
        if c0 < float(cum[0]) - 1e-6 or c1 > float(cum[-1]) + 1e-6:
            return False

        # 시작점과 끝점을 반드시 포함해 5cm 간격으로 자세 보간 (격자 사이 빈 구간 누락 방지)
        if c1 <= c0 + 1e-9:
            c_eval = np.array([c0], dtype=np.float64)
        else:
            step = min(0.05, max(0.02, self.ds * 0.25))
            n_samp = max(2, int(math.ceil((c1 - c0) / step)) + 1)
            c_eval = np.linspace(c0, c1, n_samp)

        s_eval = np.interp(c_eval, cum, st)
        d_eval = np.interp(c_eval, cum, Xs[:, 0])
        epsi_eval = np.interp(c_eval, cum, np.unwrap(Xs[:, 1]))

        xs, ys = self.track.xy(s_eval, d_eval)
        hd = np.array([self.track.heading(float(q)) for q in s_eval]) + epsi_eval
        if not (np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(hd).all()):
            return False

        c, s_ = np.cos(hd), np.sin(hd)
        pts = [np.stack([xs + lx_ * c - ly_ * s_, ys + lx_ * s_ + ly_ * c], 1) for lx_, ly_ in FRONT_PTS]
        P = np.concatenate(pts)
        n = c_eval.size
        cw = self.track.clearance(P[:, 0], P[:, 1])
        if not self._walls_ok(P, cw, n, self.creep_m_wall, relax):
            return False
        # 장애물 점(시야 밖 기억 셀의 중심 + 시야 안 실측 반사점)을 같은 물체끼리 묶어 물체별로 판정
        m_obs = self.creep_m_obs if m_obs is None else m_obs
        ox, oy = self._near_obstacles(P, self.creep_m_obs + 0.1)
        if ox.size:
            nf = len(FRONT_PTS)
            P3 = P.reshape(nf, n, 2)
            d = np.sqrt((ox[:, None] - P[None, :, 0]) ** 2 + (oy[:, None] - P[None, :, 1]) ** 2).reshape(ox.size, nf, n)
            lab = _cluster_k(ox, oy, self.link)
            for k in np.unique(lab):
                idx = np.flatnonzero(lab == k)
                dk = d[idx]
                clr = dk.min(0)                                  # (기준점, 샘플)
                # 점 집합까지의 거리는 부호가 없어 표면을 지나 안쪽으로 들어가도 '멀어짐'으로 보일 수 있다.
                # 지금 여유 안에 있는 기준점은 현재 최근접 점 부근의 표면 법선 방향으로 다가간 만큼도 여유에서 뺀다.
                j = dk[:, :, 0].argmin(0)
                c0 = clr[:, 0]
                for f in np.flatnonzero(c0 < m_obs):
                    u = self._normal(ox[idx], oy[idx], int(j[f]), P3[f, 0])
                    clr[f] = np.minimum(clr[f], c0[f] + (P3[f] - P3[f, 0]) @ u)
                if not self._sweep_ok(clr.min(0), m_obs, relax):
                    return False
        return True

    @staticmethod
    def _normal(ox: np.ndarray, oy: np.ndarray, j: int, p: np.ndarray, r: float = 0.04) -> np.ndarray:
        """점 p에서 본 장애물 표면의 바깥 법선(단위 벡터). 최근접 점 j 주변 r 이내 점들의 주성분 직선에 수직
        (스캔 잡음에 강함), 점이 적거나 모서리처럼 방향이 뚜렷하지 않으면 최근접 점에서 p로의 방향."""
        q = np.flatnonzero((ox - ox[j]) ** 2 + (oy - oy[j]) ** 2 < r * r)
        v = np.array([p[0] - ox[j], p[1] - oy[j]])
        if q.size >= 3:
            X = np.stack([ox[q], oy[q]], 1)
            m = X.mean(0)
            w, V = np.linalg.eigh(np.cov((X - m).T))
            if w[0] < 0.3 * w[1]:
                nrm = V[:, 0]
                s = (p - m) @ nrm
                return nrm if s >= 0.0 else -nrm
        return v / max(float(np.hypot(*v)), 1e-6)

    def _walls_ok(self, P: np.ndarray, cw: np.ndarray, n: int, margin: float, relax: bool = True) -> bool:
        """벽 여유 판정. 기준점별 최근접 벽 점(EDT 기울기 방향)을 같은 벽끼리 묶어, 벽마다 _sweep_ok로 판정한다.
        (한 벽에 이미 붙어 있다고 다른 벽에 대한 검사가 완화되지 않도록)"""
        cw2 = cw.reshape(len(FRONT_PTS), n)
        if not relax:
            return float(cw2.min()) >= margin
        if n < 2 or float(cw2[:, 1:].min()) >= margin:
            return True
        q = np.flatnonzero(cw < margin)
        x, y, c = P[q, 0], P[q, 1], cw[q]
        h = self.track.res
        gx = self.track.clearance(x + h, y) - self.track.clearance(x - h, y)
        gy = self.track.clearance(x, y + h) - self.track.clearance(x, y - h)
        g = np.maximum(np.hypot(gx, gy), 1e-9)
        lab = _cluster_k(x - c * gx / g, y - c * gy / g, self.link)
        smp = q % n
        for k in np.unique(lab):
            m = lab == k
            clr = np.full(n, np.inf)
            np.minimum.at(clr, smp[m], c[m])
            if not self._sweep_ok(clr, margin, relax):
                return False
        return True

    @staticmethod
    def _sweep_ok(clr, margin: float, relax: bool = True, tol: float = 0.002, floor: float = 0.005) -> bool:
        """clr: 한 물체(벽)에 대한 계획 경로상 차체 최소 여유 (clr[0] = 현재 자세).
        경로가 차체를 여유 margin 안으로, 그리고 지금보다 가까이 데려갈 때만 막는다.
        이미 margin 안에 있는 자세는 정지로 회복되지 않으므로 그것만으로는 막지 않되,
        여유 floor 아래로는 가까워지는 움직임을 허용하지 않는다 (floor 안에서는 더 가까워지지 않을 것).
        relax=False: 완화 없이 현재 자세를 포함한 모든 샘플이 margin 밖이어야 한다."""
        if not relax:
            return not bool(np.any(clr < margin))
        c0 = float(clr[0])
        lim = min(margin, max(c0 - tol, min(floor, c0)))
        return not bool(np.any(clr[1:] < lim))

    def _near_obstacles(self, P: np.ndarray, r_win: float):
        """P 근처 장애물 점 (x, y): 현재 스캔 시야 안은 실측 반사점, 시야 밖/가려진 곳은 기억 셀 중심.
        0.4 m 이내 셀은 carve되지 않고 셀 중심은 반사점에서 최대 반 셀 떨어져 있으므로, 보이는 곳은 스캔으로 판단한다."""
        e = np.zeros(0)
        if self.active.size:
            dx = self.act_x[:, None] - P[None, :, 0]
            dy = self.act_y[:, None] - P[None, :, 1]
            near = np.min(dx * dx + dy * dy, axis=1) < r_win * r_win
            mx, my = self.act_x[near].astype(np.float64), self.act_y[near].astype(np.float64)
        else:
            mx = my = e
        if self.view is None:
            return mx, my
        scan, lx, ly, yaw = self.view
        tol = self.track.mres
        if mx.size:
            rng = np.hypot(mx - lx, my - ly)
            b = np.rint((wrap_angle(np.arctan2(my - ly, mx - lx) - yaw) - ANG_MIN) / ANG_INC).astype(np.int64)
            inv = (b >= 1) & (b <= scan.size - 2)
            bc = np.clip(b, 1, scan.size - 2)
            r3 = np.minimum(np.minimum(scan[bc - 1], scan[bc]), scan[bc + 1])
            seen = inv & np.isfinite(r3) & (r3 >= rng - tol)
            mx, my = mx[~seen], my[~seen]
        # 시야 안: 현재 스캔의 비지도(장애물) 반사점. 개별 빔의 거리 잡음은 최소 여유를 잡음 꼬리만큼 비관적으로
        # 만들므로 이웃 5빔 중앙값 거리를 쓴다 (물체 가장자리는 최대 2빔 폭만 깎인다).
        sc = np.where(np.isfinite(scan) & (scan > 0.0), scan, np.inf)
        sc = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(sc, 2, mode='edge'), 5), axis=1)
        R = float(np.max(np.hypot(P[:, 0] - lx, P[:, 1] - ly))) + r_win
        k = np.flatnonzero(sc < R)
        hx = hy = e
        if k.size:
            a = yaw + ANG_MIN + ANG_INC * k
            hx, hy = lx + sc[k] * np.cos(a), ly + sc[k] * np.sin(a)
            dx = hx[:, None] - P[None, :, 0]
            dy = hy[:, None] - P[None, :, 1]
            q = np.min(dx * dx + dy * dy, axis=1) < r_win * r_win
            hx, hy = hx[q], hy[q]
            if hx.size:
                o = self.track.clearance(hx, hy) > self.obs_edt
                hx, hy = hx[o], hy[o]
        return np.concatenate([mx, hx]), np.concatenate([my, hy])

    def fwd_clear(self, x: float, y: float, yaw: float, dl: float, dist: float) -> bool:
        for i in (1, 2, 3):
            cw, co = self.body_clearance(x, y, yaw, dl, -dist * i / 3)
            if cw < self.creep_m_wall or co < self.creep_m_obs:
                return False
        return True
