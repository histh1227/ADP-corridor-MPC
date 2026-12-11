#!/bin/bash
# 시뮬레이터(RViz 포함), race_manager(장애물 배치 + 랩 기록), 주행 노드를 한 번에 실행한다.
#
# 사용법: bash scripts/run_avoid.sh <장애물 수> <시드> [맵 이름] [--laps N] [--time 초]
#         bash scripts/run_avoid.sh --stop      # 이전 실행이 남긴 프로세스 정리
# 종료:   Ctrl-C. 모든 프로세스를 정리한 뒤 race_manager 결과 요약을 출력한다.
# 결과:   ~/race_logs/<시각>_obs<N>_seed<S>/ (summary.txt, base.log, race.log, driver.log),
#         ~/race_logs/latest 는 마지막 실행 폴더를 가리킨다.
#         race_manager JSON 은 <race_stack>/race_result/race_result_<시각>.json

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SELF="$HERE/scripts/run_avoid.sh"

usage() {
  cat <<EOF
사용법: bash $SELF <장애물 수> <시드> [맵 이름] [--laps N] [--time 초]
        bash $SELF --stop
  장애물 수   race_manager 가 랩마다 놓는 장애물 수 (0 이상 정수, 기본 4)
  시드        race_manager 시드 (0 이상이면 같은 배치 재현, -1 이면 매번 무작위, 기본 -1)
  맵 이름     stack_master/maps 아래 폴더 이름 (기본 berlin)
  --laps N    N 랩을 마치면 스스로 종료 (기본: Ctrl-C 까지 계속 주행)
  --time 초   주행 시작 후 지정한 시간이 지나면 스스로 종료
  --stop      이전 실행이 남긴 시뮬레이터 / race_manager / 주행 노드를 정리하고 끝낸다
예:
  bash $SELF 1 42                         # 장애물 1개, 시드 42, Ctrl-C 로 종료
  bash $SELF 5 42 --laps 10 --time 180    # 10 랩 또는 3 분 중 먼저 오는 쪽에서 종료
EOF
}

die() { echo "[오류] $*" >&2; exit 1; }
bad_arg() { echo "[오류] $*" >&2; echo "도움말: bash $SELF --help" >&2; exit 2; }

POS=()
MAX_LAPS=0
MAX_TIME=0
STOP_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --stop) STOP_ONLY=1 ;;
    --laps) [ $# -ge 2 ] || bad_arg "--laps 뒤에 랩 수가 필요합니다"; MAX_LAPS=$2; shift ;;
    --laps=*) MAX_LAPS=${1#*=} ;;
    --time) [ $# -ge 2 ] || bad_arg "--time 뒤에 초 단위 시간이 필요합니다"; MAX_TIME=$2; shift ;;
    --time=*) MAX_TIME=${1#*=} ;;
    -[0-9]*) POS+=("$1") ;;
    -*) bad_arg "알 수 없는 옵션: $1" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[ ${#POS[@]} -le 3 ] || bad_arg "인자가 너무 많습니다: ${POS[*]}"
NOBS=${POS[0]:-4}
SEED=${POS[1]:--1}
MAP=${POS[2]:-berlin}
[[ $NOBS =~ ^[0-9]+$ ]] || bad_arg "장애물 수는 0 이상의 정수여야 합니다: '$NOBS'"
[[ $SEED =~ ^-?[0-9]+$ ]] && [ "$SEED" -ge -1 ] || bad_arg "시드는 -1 또는 0 이상의 정수여야 합니다: '$SEED'"
[[ $MAX_LAPS =~ ^[0-9]+$ ]] || bad_arg "--laps 값은 0 이상의 정수여야 합니다: '$MAX_LAPS'"
[[ $MAX_TIME =~ ^[0-9]+$ ]] || bad_arg "--time 값은 0 이상의 정수(초)여야 합니다: '$MAX_TIME'"

# 1. ForzaETH race_stack 탐색
STACK=""
for cand in "$FORZA_STACK_DIR" "$HOME/forza_ws/race_stack" "/home/misys/forza_ws/race_stack" "$HOME/race_stack"; do
  if [ -n "$cand" ] && [ -f "$cand/install/setup.bash" ]; then
    STACK=$(cd "$cand" && pwd)
    break
  fi
done
[ -n "$STACK" ] || die "ForzaETH race_stack(install/setup.bash)을 찾을 수 없습니다. 경로가 다르면 FORZA_STACK_DIR=<race_stack 경로> 를 앞에 붙여 실행하세요."

# 이 사용자의 시뮬레이터 / race_manager / 주행 노드 프로세스 (중복 실행 방지와 --stop 정리에 사용)
GUARD="ros2 launch (stack_master|race_manager)|nodes/avoid_node.py|$STACK/install/|/opt/ros/humble/lib/(nav2_map_server|nav2_lifecycle_manager|robot_localization|robot_state_publisher)/"
RVIZ_PAT="rviz2 -d $STACK/forza_rviz.rviz|rviz2 -d /home/misys/forza_ws/race_stack/forza_rviz.rviz"
leftovers() { pgrep -u "$(id -u)" -f "$GUARD|$RVIZ_PAT" | paste -sd, -; }
show_pids() { ps -o pid=,args= -p "$1" | cut -c1-150; }

stop_leftovers() {
  local pids
  pids=$(leftovers)
  if [ -z "$pids" ]; then
    echo "정리할 프로세스가 없습니다."
    return 0
  fi
  echo "남아 있는 프로세스를 정리합니다:"
  show_pids "$pids"
  kill -INT ${pids//,/ } 2>/dev/null
  for _ in $(seq 10); do [ -z "$(leftovers)" ] && break; sleep 1; done
  pids=$(leftovers); [ -n "$pids" ] && kill -TERM ${pids//,/ } 2>/dev/null && sleep 2
  pids=$(leftovers); [ -n "$pids" ] && kill -KILL ${pids//,/ } 2>/dev/null && sleep 1
  if [ -n "$(leftovers)" ]; then
    echo "[오류] 일부 프로세스가 종료되지 않았습니다:"; show_pids "$(leftovers)"
    return 1
  fi
  echo "정리 완료."
}

if [ $STOP_ONLY -eq 1 ]; then
  stop_leftovers
  exit $?
fi

if [ -n "$(leftovers)" ]; then
  echo "[오류] 이전 실행의 프로세스가 아직 남아 있습니다 (두 개의 시뮬레이터나 주행 노드가 겹치면 결과가 망가집니다):" >&2
  show_pids "$(leftovers)" >&2
  echo "다음 명령으로 정리한 뒤 다시 실행하세요:  bash $SELF --stop" >&2
  exit 1
fi

# 2. 맵, ROS 2, 파이썬 패키지 확인
MAPS="$STACK/stack_master/maps"
export FORZA_MAPS_DIR="$MAPS"
for f in global_waypoints.json "$MAP.yaml"; do
  [ -f "$MAPS/$MAP/$f" ] || die "맵 파일이 없습니다: $MAPS/$MAP/$f
  berlin 맵은 설치 스크립트가 넣어 줍니다:  bash /home/misys/install_final_demo.sh"
done
[ -f /opt/ros/humble/setup.bash ] || die "/opt/ros/humble/setup.bash 가 없습니다 (ROS 2 Humble 환경이 아닙니다)."
source /opt/ros/humble/setup.bash
source "$STACK/install/setup.bash"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

python3 -c "import numpy, scipy, numba, casadi, yaml, PIL" 2>/dev/null \
  || die "필요한 파이썬 패키지가 없습니다. 먼저 설치 스크립트를 실행하세요:  bash /home/misys/install_final_demo.sh"


SPEC="localization.lidar_localizer:LidarLocDriver"
KW="{\"init\": \"start\", \"forbid_gt\": true, \"inner\": \"drivers.unified_corridor_mpc:UnifiedCorridorMPC\", \"profile\": \"profiles/berlin_unified.json\", \"map_name\": \"$MAP\"}"

# 3. 실행 폴더 (실행마다 새 폴더, latest 는 마지막 실행)
mkdir -p "$HOME/race_logs"
RUN_DIR="$HOME/race_logs/$(date +%Y%m%d_%H%M%S)_obs${NOBS}_seed${SEED}"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$HOME/race_logs/latest"
BASE_LOG="$RUN_DIR/base.log"; RACE_LOG="$RUN_DIR/race.log"; DRV_LOG="$RUN_DIR/driver.log"
: > "$RACE_LOG"

if [ -z "$DISPLAY" ] && [ -z "$WAYLAND_DISPLAY" ]; then
  PLOT=false
  echo "[알림] 화면(DISPLAY)이 없어 RViz 와 race_manager 결과 창은 열리지 않습니다. 주행과 기록은 그대로 진행됩니다."
else
  PLOT=true
fi

# 백그라운드 작업마다 별도 프로세스 그룹(set -m): 종료 시 그룹 단위로 신호를 보내 launch 의 자식까지 정리한다
set -m
STARTED=0
print_summary() {
  local s
  s=$(sed -n '/^\[scorer-[0-9]*\] --- seed/,/report: ros2 run race_manager/p' "$RACE_LOG" 2>/dev/null | sed -E 's/^\[scorer-[0-9]+\] ?//')
  if [ -n "$s" ]; then
    printf '%s\n' "$s" > "$RUN_DIR/summary.txt"
    echo "================ race_manager 결과 ================"
    printf '%s\n' "$s"
    echo "==================================================="
  elif [ -n "$RACE_PID" ]; then
    # scorer 가 요약을 출력하기 전에 종료된 경우: 이번 실행의 기록 파일(JSON)에서 같은 내용을 만든다
    local j
    j=$(sed -n 's/.*seed .* -> \(.*race_result_[0-9_]*\.json\).*/\1/p' "$RACE_LOG" 2>/dev/null | tail -1)
    s=$([ -f "$j" ] && python3 - "$j" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
c = d.get('collisions', {})
best = d.get('best_lap')
out = ['--- seed %s  ·  %s  ·  %d laps ---' % (d.get('seed'), d.get('map') or 'track', d.get('laps_completed', 0)),
       '  best lap    ' + ('%.2f s' % best if best is not None else '-'),
       '  collisions  %d   (obstacle %d, wall %d)' % (c.get('total', 0), c.get('obstacle', 0), c.get('wall', 0)),
       '', '  lap      time     hits   obstacle   wall']
for l in d.get('laps', []):
    out.append('  %3d  %8.2f s%7d%11d%7d%s' % (l['lap'], l['time'], l['total'], l['obstacle'], l['wall'],
                                              '   partial' if l.get('partial') else ''))
if d.get('sessions'):
    out += ['', '  session   laps      best   ended by']
    for x in d['sessions']:
        b = '%.2f s' % x['best_lap'] if x.get('best_lap') is not None else '-'
        out.append('  %7d%7d%10s   %s' % (x['id'], x['lap_count'], b, x.get('ended_by') or '(running)'))
out += ['', '  log:    ' + sys.argv[1]]
print('\n'.join(out))
PYEOF
)
    if [ -n "$s" ]; then
      printf '%s\n' "$s" > "$RUN_DIR/summary.txt"
      echo "================ race_manager 결과 ================"
      printf '%s\n' "$s"
      echo "==================================================="
    else
      echo "race_manager 요약을 찾지 못했습니다. 기록 파일: $(ls -t "$STACK"/race_result/*.json 2>/dev/null | head -1)"
    fi
  fi
  driver_stats
  echo "실행 기록 폴더: $RUN_DIR"
}
driver_stats() {  # driver.log 의 5초 보고(첫 보고는 시작 구간이라 제외)를 요약한다
  [ -s "$DRV_LOG" ] || return 0
  awk '
    / proc [0-9.]+ ms \(p99 / {
      n++
      if (n == 1) { started = 1; next }
      line = $0
      sub(/.* proc /, "", line); split(line, a, /[^0-9.]+/)   # a[1]=proc, a[3]=proc p99, a[4]=obs->cmd
      k++; proc += a[1]; lat += a[4]; if (a[3] > p99) p99 = a[3]
    }
    /watchdog stop|scan stale/ { if (started) wd++ }
    END {
      if (k == 0) exit
      printf "주행 노드: 처리 시간 평균 %.1f ms (5초 구간 p99 최대 %.0f ms), 스캔 -> 명령 평균 %.1f ms, 스캔 지연 정지 %d회\n", proc / k, p99, lat / k, wd
      if (wd > 0 || p99 > 50)
        print "[경고] 이 컴퓨터의 처리가 늦어 차가 감속하거나 멈춘 구간이 있었습니다. 다른 프로그램을 닫고 다시 실행하면 랩 시간이 좋아질 수 있습니다."
    }' "$DRV_LOG"
}
cleanup() {
  local rc=${1:-0}
  trap - EXIT INT TERM HUP
  local groups
  groups=$(jobs -p)
  exec 2> /dev/null  # 정리하면서 끝나는 백그라운드 작업마다 나오는 bash 알림을 숨긴다
  if [ -n "$groups" ]; then
    echo
    : > "$RUN_DIR/.stopping" 2>/dev/null
    echo "종료 중: 주행 노드, race_manager, 시뮬레이터를 정리합니다 (최대 20초)..."
    for g in $groups; do kill -INT -- -$g 2>/dev/null; done
    for _ in $(seq 15); do
      local alive=0
      for g in $groups; do kill -0 -- -$g 2>/dev/null && alive=1; done
      [ $alive -eq 0 ] && break
      sleep 1
    done
    for g in $groups; do kill -TERM -- -$g 2>/dev/null; done
    sleep 1
    for g in $groups; do kill -KILL -- -$g 2>/dev/null; done
  fi
  [ $STARTED -eq 1 ] && print_summary
  if [ -n "$(leftovers)" ]; then
    echo "[경고] 정리되지 않은 프로세스가 있습니다. 다음 명령으로 정리하세요:  bash $SELF --stop"
  fi
  exit "$rc"
}
trap 'cleanup $?' EXIT
trap 'cleanup 0' INT
trap 'cleanup 143' TERM
trap 'cleanup 129' HUP

wait_for() {  # wait_for <패턴> <파일> <제한 초> <pid>
  local t=0
  until grep -qE "$1" "$2" 2>/dev/null; do
    sleep 1 & wait $!  # 백그라운드 sleep + wait: 기다리는 동안에도 Ctrl-C 가 바로 정리 루틴으로 간다
    t=$((t + 1))
    if [ $t -ge "$3" ] || ! kill -0 "$4" 2>/dev/null; then
      echo "[오류] 실행 실패: '$1' 이(가) $2 에 ${t}초 동안 나타나지 않았습니다. 마지막 로그:"
      tail -20 "$2"
      exit 1
    fi
  done
}

echo "맵 $MAP, 장애물 $NOBS개, 시드 $SEED, 기록 폴더 $RUN_DIR"
STARTED=1
# numba 캐시 확인 (캐시가 맞으면 몇 초, 없거나 다른 CPU 에서 만든 것이면 다시 컴파일): 시뮬레이터 시작과 병렬로
(cd "$HERE" && OMP_NUM_THREADS=1 exec python3 "$HERE/scripts/warmup_numba.py" > "$RUN_DIR/warmup.log" 2>&1) &
WARM_PID=$!
cd "$STACK"
ros2 launch stack_master base_system_launch.xml map_name:="$MAP" sim:=true pose_source:=gt > "$BASE_LOG" 2>&1 &
BASE_PID=$!
wait_for "Managed nodes are active" "$BASE_LOG" 180 $BASE_PID
echo "[1/3] 시뮬레이터 준비 완료 ($MAP)"

RACE_PID=""
if ros2 pkg prefix race_manager > /dev/null 2>&1; then
  ros2 launch race_manager race_manager_launch.xml map_name:="$MAP" seed:="$SEED" num_obstacles:="$NOBS" plot:=$PLOT > "$RACE_LOG" 2>&1 &
  RACE_PID=$!
  wait_for "lap 0 \[" "$RACE_LOG" 120 $RACE_PID
  echo "[2/3] race_manager 준비 완료 (장애물 $NOBS개, 시드 $SEED)"
else
  echo "[2/3] [경고] race_manager 패키지가 없습니다: 장애물 없이 주행하며 랩 기록도 없습니다"
fi

# 차는 시뮬레이터 설정(sim.yaml)의 출발 포즈에서 그대로 출발한다. 주행 노드는 그 자리에서 LiDAR 로 위치를 잡는다.
if kill -0 $WARM_PID 2>/dev/null; then
  echo "      numba 커널 컴파일을 기다리는 중 (이 컴퓨터에서 처음 실행할 때만 30초~2분)..."
fi
wait $WARM_PID || { tail -20 "$RUN_DIR/warmup.log"; die "numba 사전 컴파일 실패: $RUN_DIR/warmup.log"; }

(cd "$HERE" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  exec python3 "$HERE/nodes/avoid_node.py" "$SPEC" "$KW" 50 > "$DRV_LOG" 2>&1) &
DRV_PID=$!
wait_for "avoid driver ready|Traceback" "$DRV_LOG" 180 $DRV_PID
grep -q Traceback "$DRV_LOG" && { cat "$DRV_LOG"; exit 1; }

if [ "$PLOT" = true ] && grep -qE "\[rviz2-[0-9]+\]: process has died" "$BASE_LOG"; then
  echo "[경고] RViz 가 열리지 않았습니다 (주행은 계속됩니다). 화면 연결을 확인하세요: $BASE_LOG"
fi
LIMITS=""
[ "$MAX_LAPS" -gt 0 ] && LIMITS="$MAX_LAPS 랩"
[ "$MAX_TIME" -gt 0 ] && LIMITS="${LIMITS:+$LIMITS 또는 }${MAX_TIME}초"
echo "[3/3] 주행 시작 (종료: Ctrl-C${LIMITS:+, 자동 종료: $LIMITS})"
echo "      로그: $RUN_DIR/{base,race,driver}.log"

# race_manager 의 랩 / 충돌 기록과 주행 노드 오류만 화면에 보여 준다
tail -n +1 -F "$RACE_LOG" 2>/dev/null \
  | grep --line-buffered -E "\[scorer\]: (lap [0-9]+  |crossed the line|(obstacle|wall) collision #|car was moved|crossing ignored)" \
  | sed -u -E -e 's/^.*\[scorer\]: /  /' -e '0,/crossed the line/{/car was moved/d}' &
# 종료 중에 노드가 내는 메시지는 화면에 옮기지 않는다 (driver.log 에는 남는다)
tail -n 0 -F "$DRV_LOG" 2>/dev/null | grep --line-buffered -E "\[ERROR\]|Traceback" \
  | while IFS= read -r line; do [ -e "$RUN_DIR/.stopping" ] || printf '%s\n' "$line"; done &

T0=$(date +%s)
while :; do
  sleep 1 & wait $!
  if ! kill -0 $BASE_PID 2>/dev/null; then
    echo "[오류] 시뮬레이터가 멈췄습니다. 로그: $BASE_LOG"; tail -15 "$BASE_LOG"; exit 1
  fi
  if ! kill -0 $DRV_PID 2>/dev/null; then
    echo "[오류] 주행 노드가 종료되었습니다. 로그: $DRV_LOG"; tail -15 "$DRV_LOG"; exit 1
  fi
  if [ -n "$RACE_PID" ] && ! kill -0 $RACE_PID 2>/dev/null; then
    echo "[오류] race_manager 가 멈췄습니다. 로그: $RACE_LOG"; tail -15 "$RACE_LOG"; exit 1
  fi
  if [ "$MAX_LAPS" -gt 0 ] && [ "$(grep -cE '\[scorer\]: lap [0-9]+  ' "$RACE_LOG")" -ge "$MAX_LAPS" ]; then
    echo "  $MAX_LAPS 랩 완료: 자동 종료합니다"; exit 0
  fi
  if [ "$MAX_TIME" -gt 0 ] && [ $(( $(date +%s) - T0 )) -ge "$MAX_TIME" ]; then
    echo "  ${MAX_TIME}초 경과: 자동 종료합니다"; exit 0
  fi
done
