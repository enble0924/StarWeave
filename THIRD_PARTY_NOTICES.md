# StarWeave 0.14.1에서 사용하는 외부 소프트웨어와 자료

이 문서는 주요 의존성과 데이터의 출처를 안내합니다. 공개판의 개인 사용 안내, 사용 중인 라이브러리의 원본 소스와 고지 위치는 [NOTICE.md](NOTICE.md)에서 확인할 수 있습니다. 아래 표의 라이선스는 각각 해당 구성 요소에 적용됩니다.

## 주요 의존성

| 구성 요소 | 용도 | 이용 조건 및 원문 |
| --- | --- | --- |
| [Python](https://docs.python.org/3/license.html) | 실행 환경 | PSF License 및 포함 구성 요소별 조건 |
| [PySide6 및 Shiboken6](https://doc.qt.io/qtforpython-6/licenses.html), [Qt](https://doc.qt.io/qt-6/licensing.html) | QtCore, QtGui, QtWidgets 화면과 입력 | 해당 모듈의 오픈소스 사용 시 LGPL v3 등. 개별 플러그인과 추가 모듈은 각각 확인 |
| [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) | 수치 계산과 영상 처리 | BSD 3-Clause 등. 배포 파일에 포함된 수치 라이브러리와 런타임의 별도 고지 참조 |
| [OpenCV 및 Python 패키지](https://github.com/opencv/opencv-python#licensing) | 영상 처리 | OpenCV 코어 Apache 2.0, 패키징 스크립트 MIT. FFmpeg 등은 패키지의 `LICENSE-3RD-PARTY.txt` 참조 |
| [Astropy](https://github.com/astropy/astropy) | FITS와 천문 좌표 | BSD 3-Clause. WCSLIB 등은 별도 조건 적용 |
| [tifffile](https://github.com/cgohlke/tifffile) | TIFF 입출력 | BSD 3-Clause |
| [Pillow](https://github.com/python-pillow/Pillow) | 미리보기와 이미지 입출력 | MIT-CMU 및 포함 코덱별 조건 |
| [rawpy](https://github.com/letmaik/rawpy), [LibRaw](https://www.libraw.org/about) | 카메라 RAW 읽기 | rawpy MIT. LibRaw는 rawpy 배포본의 `LICENSE.LibRaw`에 수록된 LGPL v2.1 참조 |
| [ESA tetra3](https://github.com/esa/tetra3) | 별 패턴 대조와 기본 탐색 데이터베이스 | Apache 2.0. 사용 리비전과 압축 파일 해시는 `pyproject.toml`에 명시 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | 선택 설치하는 로컬 자동화 인터페이스 | MIT |

## 측광 자료와 색 변환

- 별의 위치와 분광 측광에는 유럽우주국(ESA)의 [Gaia](https://www.cosmos.esa.int/web/gaia) 임무에서 얻어 Gaia Data Processing and Analysis Consortium(DPAC)이 처리한 자료를 사용합니다. 해당 처리에는 Gaia Multilateral Agreement에 참여한 국가 기관들의 지원이 있었습니다. [Gaia Archive](https://gea.esac.esa.int/archive/)에서 DR3 자료를 확인할 수 있습니다.
- 분광 표본은 [Zenodo의 Siril Gaia DR3 추출 자료](https://doi.org/10.5281/zenodo.17988559)와 [데이터 형식 설명](https://doi.org/10.5281/zenodo.14697486)을 참고합니다. 온라인 조회를 허용하면 ESA에 검색 중심의 천구 좌표와 검색 반경을 보내며 Zenodo에는 필요한 자료 구간을 요청합니다. 이 조회에는 사진 파일과 촬영지 GPS가 포함되지 않습니다.
- 개별 카메라 응답은 해당 컴퓨터에 별도로 설치된 센서 프로필이나 사용자가 지정한 CSV에서 읽습니다. 프로필이 없어도 일반 RGB 근사 응답을 선택할 수 있습니다. 관측 영역별 카탈로그 캐시와 개별 카메라 프로필은 소스에 포함하지 않습니다. 이 자료를 별도로 공유하려면 해당 제공자의 조건을 확인하세요.
- 색 변환에는 [Wyman, Sloan, Shirley의 CIE 관측자 근사식](https://jcgt.org/published/0002/02/01/)과 [W3C의 색 공간 변환 자료](https://www.w3.org/TR/css-color-4/#color-conversion-code)를 참고했습니다.

## 프로그램과 실행 환경의 구분

공개용 MSI는 StarWeave 코드, 설치 안내, 라이선스 문서 및 공식 다운로드 목록을 담습니다. 설치 화면과 첫 실행 화면은 StarWeave 전용입니다. MSI에 Qt, Python, LibRaw, ESA 데이터베이스, WiX 실행 모듈을 묶지 않습니다. 첫 실행 때 사용자가 동의하면 각 외부 파일을 공식 서버에서 직접 받습니다. MSI 빌드 도구는 [WiX 3.14.1](https://github.com/wixtoolset/wix3/releases/tag/wix3141rtm)입니다.

## 별도로 실행 환경까지 묶어 타인에게 전달할 때

Qt와 PySide6를 [LGPL v3](https://www.gnu.org/licenses/lgpl-3.0.html) 조건으로 포함할 경우 사용자가 해당 라이브러리를 교체하고 수정본으로 프로그램을 실행할 수 있어야 합니다. 수정과 디버깅에 필요한 역공학을 제한하지 마세요. 사용 사실과 권리를 명시하고 LGPL v3 및 [GPL v3](https://www.gnu.org/licenses/gpl-3.0.html) 원문, 해당 버전의 전체 대응 소스 제공 방법, 교체·설치 안내를 준비하세요. [Qt의 배포 안내](https://www.qt.io/development/open-source-lgpl-obligations)를 참고하세요.

실제 빌드에 포함된 라이브러리, 코덱, 플러그인, 실행 환경의 목록을 확인하세요. LibRaw와 FFmpeg 등 [LGPL v2.1](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html) 구성 요소 및 다른 의존성의 고지와 소스 제공 조건도 각각 적용됩니다. PyInstaller 사용 시 [부트로더 배포 예외](https://pyinstaller.org/en/stable/license.html)를 확인하세요. 이 안내만으로 설치 파일에 동봉해야 할 개별 라이선스 원문과 소스 제공 의무를 충족하지는 않습니다.
