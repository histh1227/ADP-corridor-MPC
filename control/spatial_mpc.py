"""단일 공간(Spatial) LTV-MPC 및 HPIPM(ctypes) 솔버 모듈.

기존 cmpc_berlin_tt.py의 _Hpipm 래퍼, _build_hpipm, _mpc 로직을 분리했다.

시간 대신 레이싱라인 진행거리 s 를 독립변수로 쓰는 횡방향 LTV-MPC 하나만 있다 (모드 전환 없음).
- 상태 x = [d 횡오프셋, mu 헤딩오차, beta 슬립각, r 요레이트, delta 조향각], 입력 u = 조향 속도
- 예측 속도 프로파일을 따라 single-track 모델을 선형화하고, 각 구간을 행렬 지수로 정확히 이산화한다
- 제약: 차체 앞뒤 여러 점(lpts)이 DP 통로 안에 있을 것, 횡가속도 |v*r| <= a_lat_hard (둘 다 소프트 슬랙),
  |delta| <= STEER_MAX, |u| <= STEER_RATE
- 비용: DP 경로 추종(q_d), 헤딩오차(q_mu), 레이싱라인 곡률 대비 속도 방향 변화율 오차(q_a * v^2), 조향 속도(r_w)
  (lam_c = 1: r + beta_dot = v * 주행 경로 곡률을 v * 레이싱라인 곡률에 맞춘다. lam_c = 0: 요레이트 r 만)
QP 는 casadi 패키지에 들어 있는 libhpipm.so 를 ctypes 로 직접 호출해 푼다 (추가 설치 없음).
"""
import math
import os
import numpy as np

from common.numba_kernels import _expm_fr_k, _hp_slack_k, _mpc_hp_k
from common.vehicle_params import STEER_RATE


class _Hpipm:
    """CasADi 내장 libhpipm.so를 ctypes로 직접 호출하는 경량 OCP QP IPM 래퍼."""

    def __init__(self, N, nx, nu, nbx, nbu, ng, ns, idxbx, idxbu, idxs, Zl, Zu, zl, zu, R, iter_max=30,
                 tol=(1e-5, 1e-6, 1e-6, 1e-6), mode=1):
        import ctypes as C
        import casadi
        path = os.path.join(os.path.dirname(casadi.__file__), 'libhpipm.so')
        lib = C.CDLL(path)
        self.C, self.lib, self.N = C, lib, N
        vp, ip, sz = C.c_void_p, C.c_int, C.c_size_t
        for name in ('d_ocp_qp_dim_strsize', 'd_ocp_qp_strsize', 'd_ocp_qp_sol_strsize', 'd_ocp_qp_ipm_arg_strsize',
                     'd_ocp_qp_ipm_ws_strsize'):
            getattr(lib, name).restype = sz
        lib.d_ocp_qp_dim_memsize.restype = sz
        lib.d_ocp_qp_dim_memsize.argtypes = [ip]
        for name in ('d_ocp_qp_memsize', 'd_ocp_qp_sol_memsize', 'd_ocp_qp_ipm_arg_memsize'):
            getattr(lib, name).restype = sz
            getattr(lib, name).argtypes = [vp]
        lib.d_ocp_qp_ipm_ws_memsize.restype = sz
        lib.d_ocp_qp_ipm_ws_memsize.argtypes = [vp, vp]
        keep = []

        def buf(n):
            b = C.create_string_buffer(int(n) + 64)
            keep.append(b)
            return C.addressof(b)

        def iarr(lst):
            a = np.ascontiguousarray(np.array(lst, dtype=np.int32))
            keep.append(a)
            return a

        self.dim = buf(lib.d_ocp_qp_dim_strsize())
        lib.d_ocp_qp_dim_create.argtypes = [ip, vp, vp]
        lib.d_ocp_qp_dim_create(N, self.dim, buf(lib.d_ocp_qp_dim_memsize(N)))
        lib.d_ocp_qp_dim_set_all.argtypes = [vp] * 7
        arrs = [iarr(a) for a in (nx, nu, nbx, nbu, ng, ns)]
        lib.d_ocp_qp_dim_set_all(*[a.ctypes.data for a in arrs], self.dim)
        self.qp = buf(lib.d_ocp_qp_strsize())
        lib.d_ocp_qp_create.argtypes = [vp, vp, vp]
        lib.d_ocp_qp_create(self.dim, self.qp, buf(lib.d_ocp_qp_memsize(self.dim)))
        self.sol = buf(lib.d_ocp_qp_sol_strsize())
        lib.d_ocp_qp_sol_create.argtypes = [vp, vp, vp]
        lib.d_ocp_qp_sol_create(self.dim, self.sol, buf(lib.d_ocp_qp_sol_memsize(self.dim)))
        self.arg = buf(lib.d_ocp_qp_ipm_arg_strsize())
        lib.d_ocp_qp_ipm_arg_create.argtypes = [vp, vp, vp]
        lib.d_ocp_qp_ipm_arg_create(self.dim, self.arg, buf(lib.d_ocp_qp_ipm_arg_memsize(self.dim)))
        lib.d_ocp_qp_ipm_arg_set_default.argtypes = [ip, vp]
        lib.d_ocp_qp_ipm_arg_set_default(mode, self.arg)
        for nm, val, typ in (('iter_max', iter_max, C.c_int), ('tol_stat', tol[0], C.c_double),
                             ('tol_eq', tol[1], C.c_double), ('tol_ineq', tol[2], C.c_double),
                             ('tol_comp', tol[3], C.c_double)):
            f = getattr(lib, 'd_ocp_qp_ipm_arg_set_' + nm)
            f.argtypes = [vp, vp]
            v = typ(val)
            keep.append(v)
            f(C.addressof(v), self.arg)
        self.ws = buf(lib.d_ocp_qp_ipm_ws_strsize())
        lib.d_ocp_qp_ipm_ws_create.argtypes = [vp, vp, vp, vp]
        lib.d_ocp_qp_ipm_ws_create(self.dim, self.arg, self.ws, buf(lib.d_ocp_qp_ipm_ws_memsize(self.dim, self.arg)))
        for nm in ('A', 'B', 'b', 'Q', 'S', 'R', 'q', 'r', 'lbx', 'ubx', 'lbu', 'ubu', 'idxbx', 'idxbu', 'C', 'D', 'lg',
                   'ug', 'Zl', 'Zu', 'zl', 'zu', 'idxs', 'lls', 'lus'):
            f = getattr(lib, 'd_ocp_qp_set_' + nm)
            f.argtypes = [ip, vp, vp]
            f.restype = None
        lib.d_ocp_qp_ipm_solve.argtypes = [vp, vp, vp, vp]
        lib.d_ocp_qp_ipm_get_status.argtypes = [vp, vp]
        lib.d_ocp_qp_ipm_get_iter.argtypes = [vp, vp]
        self.keep = keep
        self.nx, self.nu, self.ng, self.ns = list(nx), list(nu), list(ng), list(ns)
        for k in range(N + 1):
            if nbx[k]:
                lib.d_ocp_qp_set_idxbx(k, iarr(idxbx[k]).ctypes.data, self.qp)
            if nbu[k]:
                lib.d_ocp_qp_set_idxbu(k, iarr(idxbu[k]).ctypes.data, self.qp)
            if nu[k]:
                Rk = np.ascontiguousarray(R[k], dtype=float)
                keep.append(Rk)
                lib.d_ocp_qp_set_R(k, Rk.ctypes.data, self.qp)
                Sk = np.zeros(nu[k] * nx[k])
                keep.append(Sk)
                lib.d_ocp_qp_set_S(k, Sk.ctypes.data, self.qp)
                rk = np.zeros(nu[k])
                keep.append(rk)
                lib.d_ocp_qp_set_r(k, rk.ctypes.data, self.qp)
            if ns[k]:
                lib.d_ocp_qp_set_idxs(k, iarr(idxs[k]).ctypes.data, self.qp)
                for nm, val in (('Zl', Zl[k]), ('Zu', Zu[k]), ('zl', zl[k]), ('zu', zu[k]), ('lls', np.zeros(ns[k])),
                                ('lus', np.zeros(ns[k]))):
                    a = np.ascontiguousarray(val, dtype=float)
                    keep.append(a)
                    getattr(lib, 'd_ocp_qp_set_' + nm)(k, a.ctypes.data, self.qp)
            if ng[k] and nu[k]:
                Dk = np.zeros(ng[k] * nu[k])
                keep.append(Dk)
                lib.d_ocp_qp_set_D(k, Dk.ctypes.data, self.qp)
        self.status = C.c_int(0)
        self.iters = C.c_int(0)

    def setup_all(self, nbx, nbu, idxbx, idxbu, idxs, Zl, zl, R):
        """매 주기 값만 바뀌는 행렬(A, B, Q, 제약 등)을 numpy 버퍼로 한 번 할당하고 포인터 배열을 만들어 둔다.

        Numba 커널이 이 버퍼를 직접 채우므로 solve 때 파이썬 쪽 복사나 재할당이 없다.
        """
        C, N, lib = self.C, self.N, self.lib
        nx, nu, ng, ns = self.nx, self.nu, self.ng, self.ns
        P = lambda arrs: (C.c_void_p * (N + 1))(*[a.ctypes.data if a is not None and a.size else None for a in arrs])
        z = lambda n: np.zeros(max(int(n), 1))
        self.bA = np.zeros((N + 1, 5, 5))
        self.bB = np.zeros((N + 1, 1, 5))
        self.bb = np.zeros((N + 1, 5))
        self.bQ = np.zeros((N + 1, 5, 5))
        self.bq = np.zeros((N + 1, 5))
        mg = max(ng)
        self.bC = np.zeros((N + 1, 5, mg))
        self.blg = np.zeros((N + 1, mg))
        self.bug = np.zeros((N + 1, mg))
        mbx = max(nbx)
        self.blbx = np.zeros((N + 1, mbx))
        self.bubx = np.zeros((N + 1, mbx))
        self.keep_all = []
        k_ = self.keep_all
        S_ = [z(nu[k] * nx[k]) for k in range(N + 1)]
        R_ = [np.ascontiguousarray(R[k], dtype=float).ravel() if nu[k] else z(1) for k in range(N + 1)]
        r_ = [z(nu[k]) for k in range(N + 1)]
        D_ = [z(ng[k] * nu[k]) for k in range(N + 1)]
        ibx = [np.array(idxbx[k], dtype=np.int32) for k in range(N + 1)]
        ibu = [np.array(idxbu[k], dtype=np.int32) for k in range(N + 1)]
        lbu = [np.full(max(nbu[k], 1), -STEER_RATE * 0.95) for k in range(N + 1)]
        ubu = [np.full(max(nbu[k], 1), STEER_RATE * 0.95) for k in range(N + 1)]
        Zl_ = [np.array(Zl[k] if ns[k] else [0.0], dtype=float) for k in range(N + 1)]
        zl_ = [np.array(zl[k] if ns[k] else [0.0], dtype=float) for k in range(N + 1)]
        isx = [np.array(idxs[k] if ns[k] else [0], dtype=np.int32) for k in range(N + 1)]
        isr = []
        for k in range(N + 1):
            nb = nbx[k] + nbu[k]
            a = -np.ones(nb + ng[k], dtype=np.int32)
            for j, c in enumerate(idxs[k]):
                a[c] = j
            isr.append(a if a.size else np.zeros(1, dtype=np.int32))
        ls_ = [z(ns[k]) for k in range(N + 1)]
        k_ += [S_, R_, r_, D_, ibx, ibu, lbu, ubu, Zl_, zl_, isx, isr, ls_]
        self.p_all = [
            P([self.bA[k] for k in range(N + 1)]), P([self.bB[k] for k in range(N + 1)]),
            P([self.bb[k] for k in range(N + 1)]), P([self.bQ[k] for k in range(N + 1)]), P(S_), P(R_),
            P([self.bq[k] for k in range(N + 1)]), P(r_), P(ibx), P([self.blbx[k] for k in range(N + 1)]),
            P([self.bubx[k] for k in range(N + 1)]), P(ibu), P(lbu), P(ubu),
            P([self.bC[k] for k in range(N + 1)]), P(D_), P([self.blg[k] for k in range(N + 1)]),
            P([self.bug[k] for k in range(N + 1)]), P(Zl_), P(Zl_), P(zl_), P(zl_), P(isx), P(isr),
            P(ls_), P(ls_),
        ]
        k_ += self.p_all
        lib.d_ocp_qp_set_all.argtypes = [C.c_void_p] * 27
        lib.d_ocp_qp_set_all.restype = None
        self.sx = np.zeros((N + 1, 5))
        self.su = np.zeros((N + 1, 1))
        msz = 64
        self.sbuf = [np.zeros((N + 1, msz)) for _ in range(9)]
        self.p_sol = ([P([self.su[k] for k in range(N + 1)]), P([self.sx[k] for k in range(N + 1)])]
                      + [P([b[k] for k in range(N + 1)]) for b in self.sbuf])
        k_ += [self.sbuf, self.p_sol]
        lib.d_ocp_qp_sol_get_all.argtypes = [C.c_void_p] * 12
        lib.d_ocp_qp_sol_get_all.restype = None

    def solve_all(self):
        """버퍼의 QP 를 HPIPM IPM 으로 풀어 (status, 반복 횟수, 상태 궤적)을 반환한다 (status 0 수렴, 1 최대 반복)."""
        lib, C = self.lib, self.C
        lib.d_ocp_qp_set_all(*self.p_all, self.qp)
        lib.d_ocp_qp_ipm_solve(self.qp, self.sol, self.arg, self.ws)
        lib.d_ocp_qp_ipm_get_status(self.ws, C.addressof(self.status))
        lib.d_ocp_qp_ipm_get_iter(self.ws, C.addressof(self.iters))
        lib.d_ocp_qp_sol_get_all(self.sol, *self.p_sol)
        return self.status.value, self.iters.value, self.sx.copy()


class SpatialLTVMPC:
    """DP 통로 안에서 조향 속도를 정하는 공간(Spatial) LTV-MPC. 구조와 QP 버퍼는 시작할 때 한 번만 만든다."""

    def __init__(self, track, estimator, p: dict):
        self.n = int(p['n'])
        self.ds = float(p['ds'])
        self.lpts = tuple(p['lpts'])
        self.lpts_a = np.array(self.lpts, dtype=np.float64)
        self.v_min_plan = float(p['v_min_plan'])
        self.c_pref = float(p['c_pref'])
        self.q_d = float(p['q_d'])
        self.q_mu = float(p['q_mu'])
        self.q_a = float(p['q_a'])
        self.lam_c = float(p.get('lam_c', 0.0))
        self.r_w = float(p['r_w'])
        self.rho1 = float(p['rho1'])
        self.rho2 = float(p['rho2'])
        self.rhoa1 = float(p['rhoa1'])
        self.rhoa2 = float(p['rhoa2'])
        self.slack_near = float(p['slack_near'])
        self.slack_len = float(p['slack_len'])
        self.hp_iter = int(p['hp_iter'])
        self.hp_tol = tuple(p['hp_tol'])
        self.hp_mode = int(p['hp_mode'])
        self.ref_dp = bool(p['ref_dp'])
        # 헤딩오차 범위 (mu_lim > 0): 경로 좌표 모델은 진행 방향이 트랙 방향에서 크게 벗어나면 성립하지 않는다
        # (구간 길이의 1/cos 보정이 cos >= 0.3 에서 잘린다). 해의 |mu| 가 mu_lim 을 넘으면 같은 QP 에
        # |mu| <= mu_lim 소프트 제약(rho_mu1, rho_mu2)을 더해 다시 푼다. 넘지 않으면 해는 그대로다.
        # mu_lim_v > 0 이면 예측 속도가 그보다 낮을 때만 적용한다 (고속의 늦은 회피 계획은 건드리지 않는다).
        self.mu_lim = float(p.get('mu_lim', 0.0))
        self.rho_mu1 = float(p.get('rho_mu1', 0.0))
        self.rho_mu2 = float(p.get('rho_mu2', 0.0))
        self.mu_lim_v = float(p.get('mu_lim_v', 0.0))

        self.hp = self._build_hpipm()
        self.hp_mu = self._build_hpipm(mu_row=True) if self.mu_lim > 0.0 else None
        self.n_mu = 0

        # Numba 커널 워밍업
        _expm_fr_k(np.zeros((2, 7, 7)))
        st0 = np.arange(self.n + 1) * self.ds
        z1, zn = np.zeros(self.n + 1), np.zeros(self.n)
        hp = self.hp
        _mpc_hp_k(st0, np.zeros(5), np.zeros((self.n + 1, 5)), z1, z1 + 1.0, zn, zn + self.ds, z1, self.lpts_a,
                  track.wlo_c, track.whi_c, track.nf, track.fds, np.zeros((1, 4)), np.ones(1, dtype=np.int64), 0.1,
                  0.8, 0.1, 1.0, 1.0, 1.0, 1.0, estimator.tab_plan, hp.bA, hp.bB, hp.bb, hp.bQ, hp.bq, hp.bC, hp.blg,
                  hp.bug, hp.blbx, hp.bubx, np.zeros((self.n, len(self.lpts))), np.zeros((self.n, len(self.lpts))),
                  np.zeros((self.n, len(self.lpts))), np.zeros(self.n), 1.0, 1.0)
        _hp_slack_k(np.zeros((self.n + 1, 5)), np.zeros((self.n, len(self.lpts))),
                    np.zeros((self.n, len(self.lpts))), np.zeros((self.n, len(self.lpts))))

        self.reset()

    def _build_hpipm(self, mu_row=False):
        """N 단계 OCP QP 의 차원, 제약 인덱스, 슬랙 가중치를 정해 HPIPM 솔버를 만든다.

        단계 0 은 초기 상태를 상하한으로 고정하고, 1..N 단계는 조향각 상한 + 통로/횡가속도 소프트 제약을 둔다.
        통로 슬랙 가중치는 가까운 단계일수록 크게(slack_near, slack_len) 해 당장의 침범을 더 강하게 막는다.
        """
        N, nl = self.n, len(self.lpts)
        m = 1 if mu_row else 0
        nx = [5] * (N + 1)
        nu = [1] * N + [0]
        nbx = [5] + [1] * N
        nbu = [1] * N + [0]
        ng = [0] + [nl + 1 + m] * N
        ns = [0] + [nl + 1 + m] * N
        idxbx = [[0, 1, 2, 3, 4]] + [[4]] * N
        idxbu = [[0]] * N + [[]]
        idxs = [[]] + [[2 + j for j in range(nl + 1 + m)]] * (N - 1) + [[1 + j for j in range(nl + 1 + m)]]
        Zl, zl = [[]], [[]]
        for k in range(1, N + 1):
            fk = 1.0 + self.slack_near * math.exp(-k * self.ds / self.slack_len)
            Zl.append([2 * self.rho2 * fk] * nl + [2 * self.rhoa2] + [2 * self.rho_mu2] * m)
            zl.append([self.rho1 * fk] * nl + [self.rhoa1] + [self.rho_mu1] * m)
        R = [np.array([[2 * self.r_w]])] * N + [np.zeros((0, 0))]
        hp = _Hpipm(N, nx, nu, nbx, nbu, ng, ns, idxbx, idxbu, idxs, Zl, Zl, zl, zl, R,
                    iter_max=self.hp_iter, tol=self.hp_tol, mode=self.hp_mode)
        hp.setup_all(nbx, nbu, idxbx, idxbu, idxs, Zl, zl, R)
        if mu_row:
            # 마지막 제약 행: -mu_lim <= mu <= mu_lim (값이 고정이라 한 번만 쓴다. 커널은 앞의 nl + 1 행만 채운다)
            hp.bC[1:, 1, nl + 1] = 1.0
            hp.blg[1:, nl + 1] = -self.mu_lim
            hp.bug[1:, nl + 1] = self.mu_lim
        return hp

    def reset(self):
        """직전 해와 실패 카운터를 비운다 (sol, sol_bad, n_fail, n_resolve 는 주행기가 갱신한다)."""
        self.sol = None
        self.sol_bad = False
        self.n_fail = 0
        self.n_resolve = 0

    def solve(self, st, X0, Xbar, kr, vpred, acc, dpl, boxes, sides, w_h, dpath,
              track, tab_plan, c_tyre, a_lat_hard):
        """통로 제약 내에서 공간 LTV-MPC를 풀어 (Xs, steering_rate, slack, dt) 또는 None을 반환."""
        N, nl = self.n, len(self.lpts)
        hp = self.hp
        bx = np.array(boxes, dtype=np.float64).reshape(-1, 4)
        bsd = np.array(sides, dtype=np.int64).reshape(-1)
        base = dpath if self.ref_dp else np.zeros(N + 1)
        cmu = np.empty((N, nl))
        lgc = np.empty((N, nl))
        ugc = np.empty((N, nl))
        dt = np.empty(N)
        f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
        _mpc_hp_k(f64(st), f64(X0), f64(Xbar), f64(kr), f64(vpred), f64(acc), f64(dpl), f64(base), self.lpts_a,
                  track.wlo_c, track.whi_c, track.nf, track.fds, bx, bsd, float(w_h), float(self.v_min_plan),
                  float(self.c_pref), float(self.q_d), float(self.q_mu), float(self.q_a), float(a_lat_hard),
                  tab_plan, hp.bA, hp.bB, hp.bb, hp.bQ, hp.bq, hp.bC, hp.blg, hp.bug, hp.blbx, hp.bubx,
                  cmu, lgc, ugc, dt, float(c_tyre), float(self.lam_c))
        status, _, Xs = hp.solve_all()
        if status not in (0, 1) or not np.all(np.isfinite(Xs)):
            return None
        if (self.hp_mu is not None and (self.mu_lim_v <= 0.0 or vpred[0] < self.mu_lim_v)
                and float(np.max(np.abs(Xs[1:, 1]))) > self.mu_lim):
            h2 = self.hp_mu
            for a, b in ((h2.bA, hp.bA), (h2.bB, hp.bB), (h2.bb, hp.bb), (h2.bQ, hp.bQ), (h2.bq, hp.bq),
                         (h2.blbx, hp.blbx), (h2.bubx, hp.bubx)):
                a[...] = b
            h2.bC[:, :, :nl + 1] = hp.bC
            h2.blg[:, :nl + 1] = hp.blg
            h2.bug[:, :nl + 1] = hp.bug
            status2, _, Xs2 = h2.solve_all()
            if status2 in (0, 1) and np.all(np.isfinite(Xs2)):
                Xs = Xs2
                self.n_mu += 1
        return Xs, np.diff(Xs[:, 4]) / dt, _hp_slack_k(Xs, cmu, lgc, ugc), dt
