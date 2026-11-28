#!/bin/bash
# misys:forza_full 컨테이너에 이 주행 스택을 설치한다. 어느 폴더에서 실행해도 되고, 여러 번 실행해도 된다.
#   bash install_final_demo.sh
# 하는 일:
#   1. 저장소를 /home/misys/ADP-corridor-MPC 에 받는다 (이미 있으면 최신으로 갱신)
#   2. 빠진 파이썬 패키지만 pip --user 로 설치한다
#   3. race_stack 에 berlin 맵이 없으면 저장소의 maps/berlin 을 stack_master/maps 에 복사한다
#      (이미 있는 맵은 건드리지 않는다)
#   4. numba 커널을 미리 컴파일한다
# race_stack, f1tenth_gym, race_manager 는 수정하거나 다시 빌드하지 않는다.
# 바꿀 수 있는 값 (환경 변수): DEMO_DIR(설치 위치), DEMO_REF(브랜치/태그/커밋, 기본 main),
#   DEMO_REPO(저장소 주소), FORZA_STACK_DIR(race_stack 위치)
set -eo pipefail

REPO_URL=${DEMO_REPO:-https://github.com/histh1227/ADP-corridor-MPC.git}
REF=${DEMO_REF:-main}

say()  { echo "[install] $*"; }
warn() { echo "[install] [경고] $*" >&2; }
die()  { echo "[install] [오류] $*" >&2; exit 1; }

# root(sudo)로 실행하면 misys 사용자로 다시 실행한다: 파일 소유자와 pip --user 위치를 misys 로 맞춘다
if [ "$(id -u)" -eq 0 ]; then
  if id misys > /dev/null 2>&1 && [ -f "$0" ]; then
    say "root 로 실행됨: misys 사용자로 다시 실행합니다"
    SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
    exec sudo -u misys -H env DEMO_DIR="${DEMO_DIR:-}" DEMO_REF="$REF" DEMO_REPO="$REPO_URL" \
      FORZA_STACK_DIR="${FORZA_STACK_DIR:-}" bash "$SCRIPT" "$@"
  fi
  warn "root 로 설치합니다. misys 사용자로 실행하는 것을 권장합니다"
fi

DEST=${DEMO_DIR:-$HOME/ADP-corridor-MPC}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 0. 실행 환경 확인
[ -f /opt/ros/humble/setup.bash ] || die "/opt/ros/humble/setup.bash 가 없습니다. misys:forza_full 컨테이너 안에서 실행하세요."
STACK=""
for cand in "$FORZA_STACK_DIR" "$HOME/forza_ws/race_stack" "/home/misys/forza_ws/race_stack"; do
  if [ -n "$cand" ] && [ -f "$cand/install/setup.bash" ]; then
    STACK=$(cd "$cand" && pwd)
    break
  fi
done
[ -n "$STACK" ] || die "빌드된 ForzaETH race_stack(install/setup.bash)을 찾지 못했습니다. FORZA_STACK_DIR=<race_stack 경로> 로 지정하세요."
MAPS="$STACK/stack_master/maps"
[ -d "$MAPS" ] || die "맵 폴더가 없습니다: $MAPS"
command -v git > /dev/null || die "git 이 없습니다 (sudo apt-get install -y git)"
command -v python3 > /dev/null || die "python3 가 없습니다"
say "race_stack: $STACK"

# 1. 코드 받기 / 갱신
say "[1/4] 코드: $REPO_URL ($REF) -> $DEST"
if [ -d "$DEST/.git" ]; then
  [ -w "$DEST" ] && [ -w "$DEST/.git" ] \
    || die "$DEST 에 쓸 권한이 없습니다. 다음을 실행한 뒤 다시 설치하세요:  sudo chown -R $(id -un):$(id -gn) $DEST"
  cd "$DEST"
  origin=$(git remote get-url origin 2>/dev/null || true)
  case "$origin" in
    *ADP-corridor-MPC*) ;;
    *) die "$DEST 는 다른 저장소입니다 (origin: ${origin:-없음}). 지우거나 DEMO_DIR 로 다른 위치를 지정하세요." ;;
  esac
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    warn "$DEST 에 수정된 파일이 있어 갱신하지 않고 그대로 씁니다. 원래대로 되돌리려면:  git -C $DEST reset --hard && bash $0"
  elif ! git fetch --quiet --tags origin; then
    warn "git fetch 실패 (네트워크?): 지금 받아 둔 코드를 그대로 씁니다"
  elif git show-ref --verify --quiet "refs/remotes/origin/$REF"; then
    git checkout --quiet "$REF" 2>/dev/null || git checkout --quiet -b "$REF" "origin/$REF"
    git merge --quiet --ff-only "origin/$REF" \
      || warn "로컬 커밋이 origin/$REF 와 달라 갱신하지 않았습니다: $(git log -1 --format='%h %s')"
  else
    git checkout --quiet --detach "$REF" || die "브랜치/태그/커밋 '$REF' 를 찾을 수 없습니다"
  fi
elif [ -e "$DEST" ]; then
  die "$DEST 가 이미 있지만 git 저장소가 아닙니다. 옮기거나 지운 뒤 다시 실행하세요."
elif git clone --quiet "$REPO_URL" "$DEST"; then
  cd "$DEST"
  git checkout --quiet "$REF" 2>/dev/null || git checkout --quiet --detach "$REF" \
    || die "브랜치/태그/커밋 '$REF' 를 찾을 수 없습니다"
elif [ -f "$SCRIPT_DIR/../nodes/avoid_node.py" ]; then
  DEST=$(cd "$SCRIPT_DIR/.." && pwd)
  warn "git clone 실패 (네트워크?): 이 스크립트가 들어 있는 저장소 $DEST 를 그대로 씁니다"
  cd "$DEST"
else
  die "git clone 실패: $REPO_URL (인터넷 연결을 확인하세요)"
fi
for f in nodes/avoid_node.py scripts/run_avoid.sh scripts/warmup_numba.py requirements.txt; do
  [ -f "$DEST/$f" ] || die "저장소에 $f 가 없습니다 ($DEST)"
done
chmod +x "$DEST"/scripts/*.sh
say "      코드 버전: $(git -C "$DEST" log -1 --format='%h %s')"

# 2. 파이썬 패키지 (requirements.txt 중 없거나 버전이 다른 것만 설치)
say "[2/4] 파이썬 패키지 확인"
MISSING=$(python3 - "$DEST/requirements.txt" <<'EOF'
import re, sys
from importlib.metadata import PackageNotFoundError, version

def key(v):
    return tuple(int(x) for x in re.findall(r'\d+', v)[:3])

out = []
for line in open(sys.argv[1]):
    req = line.split('#')[0].strip()
    if not req:
        continue
    m = re.fullmatch(r'([A-Za-z0-9_.\-]+)\s*(?:(==|>=)\s*([0-9][0-9A-Za-z.]*))?', req)
    if not m:
        out.append(req)
        continue
    name, op, want = m.groups()
    try:
        have = version(name)
    except PackageNotFoundError:
        out.append(req)
        continue
    if (op == '==' and key(have) != key(want)) or (op == '>=' and key(have) < key(want)):
        out.append(req)
print(' '.join(out))
EOF
)
if [ -n "$MISSING" ]; then
  say "      설치: $MISSING"
  # shellcheck disable=SC2086
  python3 -m pip install --user --disable-pip-version-check --no-warn-script-location $MISSING \
    || die "pip 설치 실패: $MISSING"
else
  say "      필요한 패키지가 모두 있습니다"
fi
python3 - <<'EOF' || die "파이썬 패키지 확인 실패"
import os
import casadi, numba, numpy, PIL, scipy, yaml
assert os.path.exists(os.path.join(os.path.dirname(casadi.__file__), 'libhpipm.so')), 'casadi 에 libhpipm.so 가 없습니다'
print(f'[install]       numpy {numpy.__version__}, scipy {scipy.__version__}, numba {numba.__version__}, casadi {casadi.__version__}')
EOF

# 3. 맵: race_stack 에 없는 맵만 복사한다 (이미 있는 맵은 그대로 둔다)
say "[3/4] 맵 확인: $MAPS"
for src in "$DEST"/maps/*/; do
  [ -f "$src/global_waypoints.json" ] || continue
  name=$(basename "$src")
  dst="$MAPS/$name"
  if [ -f "$dst/global_waypoints.json" ]; then
    if cmp -s "$src/global_waypoints.json" "$dst/global_waypoints.json"; then
      say "      $name: 이미 있음"
    else
      warn "$name: race_stack 에 다른 버전의 맵이 이미 있어 그것을 그대로 씁니다 ($dst)"
    fi
    continue
  fi
  [ -e "$dst" ] && die "$dst 가 있지만 global_waypoints.json 이 없습니다. 폴더를 확인하세요."
  if [ -w "$MAPS" ]; then
    cp -r "$src" "$dst"
  elif sudo -n true 2> /dev/null; then
    sudo cp -r "$src" "$dst" && sudo chown -R "$(id -u):$(id -g)" "$dst"
  else
    die "$MAPS 에 쓸 권한이 없습니다. 다음을 실행한 뒤 다시 설치하세요:  sudo cp -r $src $dst"
  fi
  say "      $name: 복사함 -> $dst"
done
[ -f "$MAPS/berlin/global_waypoints.json" ] || die "berlin 맵이 없습니다: $MAPS/berlin"

# 4. ROS 2 환경 확인 + numba 커널 사전 컴파일
say "[4/4] ROS 2 환경 확인 및 numba 커널 사전 컴파일 (30초~2분)"
set +e
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$STACK/install/setup.bash"
set -e
for pkg in stack_master f1tenth_gym_ros race_manager; do
  ros2 pkg prefix "$pkg" > /dev/null 2>&1 || die "ROS 2 패키지 '$pkg' 가 race_stack 에 빌드되어 있지 않습니다"
done
export FORZA_MAPS_DIR="$MAPS"
export PYTHONPATH="$DEST${PYTHONPATH:+:$PYTHONPATH}"
cd "$DEST"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$DEST/scripts/warmup_numba.py" \
  || die "numba 사전 컴파일 실패"

echo
echo "[install] 설치 완료: $DEST ($(git -C "$DEST" log -1 --format='%h'))"
echo "[install] 실행 (장애물 수, 시드):  bash $DEST/scripts/run_avoid.sh 3 42"
echo "[install] 도움말:                   bash $DEST/scripts/run_avoid.sh --help"
