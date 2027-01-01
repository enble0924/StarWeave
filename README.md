# StarWeave 0.14

천체사진을 정렬하고 여러 장을 합친 다음 선형 상태에서 하늘 배경, 색과 별의 모양을 조절하는 한국어 데스크톱 앱입니다. Windows x64 환경을 기준으로 개발했습니다.

## 사진 보정 순서

1. **라이트 추가**로 촬영 파일을 고릅니다. 능선이나 나무가 있으면 **풍경 + 하늘**을 선택하고 스태킹합니다. 스택이 이미 있으면 **배경 추출**에서 선형 FITS 또는 TIFF를 엽니다.
2. **샘플**에서 지면과 은하수 중심에 잘못 놓인 점을 확인합니다. 필요하면 샘플을 수정하거나 능선을 지정합니다. 원본과 보정본을 같은 화면 밝기에서 비교합니다.
3. **색 보정 · 측광 · 복원**에서 필요에 따라 좌표 풀이, SPCC, 선형 노이즈 감소 및 복원을 적용합니다. 화면 자동 밝기는 미리보기용입니다.
4. **히스토그램**에서 출력할 밝기를 맞추고 **마무리**에서 설정을 적용합니다. 결과 폴더에서 선형 작업 파일과 포토샵용 16비트 TIFF를 구분해서 사용합니다.

자동 검출은 구름, 나무, 성운과 광해를 혼동할 수 있습니다. 밝은 별과 능선은 원본 크기로 확인하세요. 입력 원본은 보관하고 결과 폴더는 따로 지정하세요.

## Windows에서 실행

설치용 MSI가 있는 경우 파일을 더블클릭해 현재 사용자 계정에 설치합니다. 바탕화면이나 시작 메뉴의 **StarWeave**로 실행합니다. 일반 편집에는 Python과 Codex를 따로 설치할 필요가 없습니다. Windows 설정에서 앱을 제거할 수 있습니다.

이 소스 트리에는 설치본, 개인 사진, 이전 작업, 프로필과 관측별 카탈로그 캐시가 포함되지 않습니다.

### 소스에서 직접 실행

Python 3.12 x64와 인터넷 연결이 필요합니다. 소스 최상위 폴더에서 PowerShell로 다음 명령을 한 줄씩 실행합니다. Python 실행 명령이 다르면 첫 줄의 python을 해당 실행 파일 경로로 바꿉니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\START.cmd --check
.\START.cmd
```

설치할 때 모델 풀이용 tetra3를 지정된 GitHub 커밋에서 받습니다. 파일 해시와 나머지 의존성은 [pyproject.toml](pyproject.toml)에 있습니다. 설치 후에는 START.cmd를 더블클릭해도 됩니다.

### 테스트와 선택 기능

테스트와 로컬 MCP 서버를 함께 쓰려면 다음 명령을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test,mcp]"
.\.venv\Scripts\python.exe -B -m pytest -q
```

MCP는 선택 기능입니다. MSI는 서버를 설치하거나 클라이언트 설정을 변경하지 않습니다. 서버를 사용할 PC의 MCP 클라이언트에서 표준 입출력 방식으로 등록합니다. 실행 파일은 이 가상 환경의 python.exe이고 인수는 `-I -B -u -X utf8` 및 [mcp_stdio.py](mcp_stdio.py)의 절대 경로입니다. 기본 입력 폴더는 사용자 홈 아래 `Pictures/StarWeave`이고 결과는 그 아래 `MCP`에 저장됩니다. 별도 입력 폴더는 서버 환경 변수 `STARWEAVE_INPUT_ROOTS`에 절대 경로로 지정합니다. Windows에서는 여러 경로를 세미콜론으로 구분합니다.

### 측광과 센서 응답

- 좌표 풀이는 tetra3 기본 자료를 사용합니다. 측광은 별도 로컬 카탈로그를 선택하거나 Gaia 온라인 조회를 허용해 사용합니다. 온라인 요청에는 하늘 좌표와 시야 정보가 사용됩니다. 사진 원본과 촬영지 GPS를 전송하지 않습니다.
- 다른 PC에서 특정 카메라 응답이 보이지 않으면 해당 PC에 센서 자료를 준비하거나 일반 RGB 근사를 사용합니다. 사용자 CSV는 홈 아래 `Documents/StarWeave/profiles`에 둡니다. 첫 줄은 `wavelength_nm,R,G,B` 형식이고, 파장은 나노미터 단위이며 RGB 응답은 0~1입니다.

## Windows 패키지 빌드

Python 3.12 x64에서 별도의 깨끗한 빌드 환경을 사용합니다. 아래는 소스 최상위 폴더 기준입니다. 기존 dist 폴더가 있다면 새 출력 위치를 지정하세요.

```powershell
python -m venv .venv-build
.\.venv-build\Scripts\python.exe -m pip install . pyinstaller==6.22.3
.\packaging\build-windows.ps1 -Python .\.venv-build\Scripts\python.exe
```

완료되면 `dist/StarWeave` 폴더 전체가 독립 실행본입니다. 내부 폴더와 실행 파일을 함께 유지하세요. 빌드 스크립트는 창 초기화와 FITS·TIFF 입출력, 좌표 풀이 데이터 로드를 검사합니다.

MSI가 필요하면 [WiX 3.14.1](https://github.com/wixtoolset/wix3/releases/tag/wix3141rtm)의 wix314-binaries.zip을 별도의 빌드 도구 폴더에 압축 해제합니다. 아래 예시는 해당 폴더 이름이 tools-wix인 경우입니다. 새로 빌드한 실행 폴더에 개인 파일이 섞이지 않았는지 먼저 확인하세요.

```powershell
.\.venv-build\Scripts\python.exe -B .\windows\build_msi.py .\dist\StarWeave .\tools-wix .\dist\StarWeave-0.14.0-win-x64.msi
```

## 배포와 외부 소프트웨어

StarWeave 자체의 공개 이용허락 조건은 아직 지정하지 않았습니다. [외부 소프트웨어 및 데이터 고지](THIRD_PARTY_NOTICES.md)를 확인하세요. 설치 파일을 다른 사람에게 재배포하려면 실제로 포함된 라이브러리별 고지와 소스 제공 조건 등을 추가로 검토해야 합니다.
