# StarWeave 0.14.1 · 외부 소프트웨어와 개인정보 안내

Windows 10·11 x64용 온라인 설치판입니다. 원본은 따로 보관하고, 공유할 결과 파일과 그 안의 촬영 정보를 확인하세요.

StarWeave 0.14.1 공개판은 누구나 개인적인 사진 편집을 위해 무료로 내려받아 설치하고 사용할 수 있습니다. 이 안내는 StarWeave 자체에 관한 것으로, 오픈소스 구성 요소의 라이선스가 보장하는 사용·수정·배포 권리를 제한하지 않습니다.

## 설치와 네트워크 사용

- **첫 실행 시 동의하면** 사용자 PC가 Python.org, PyPI 파일 서버와 GitHub의 ESA 저장소에서 실행 환경, 패키지, 별 위치 대조 자료를 내려받습니다. 다운로드할 파일의 이름, 크기, SHA-256과 주소는 설치 폴더의 `runtime.lock.tsv`에 있습니다.
- **일반 편집**에서는 사진을 이 PC에서 처리합니다. 스태킹, 배경 추출, 복원에 사진을 서버로 보낼 필요가 없습니다.
- **측광** 탭에서 **Gaia 온라인 조회 허용**을 켜면 필요한 별을 찾기 위해 하늘의 중심 좌표와 검색 반경을 [ESA Gaia Archive](https://gea.esac.esa.int/archive/)에 보냅니다. 분광 자료가 필요하면 [Zenodo](https://zenodo.org/records/17988559)에서 해당 하늘 영역의 파일 일부를 요청합니다. 이 요청에 사진, 로컬 파일 경로, 촬영지 GPS는 포함되지 않습니다. 로컬 카탈로그를 사용하려면 온라인 조회를 꺼 두세요.
- 외부 서버는 연결 시 IP 주소, 요청 시간, 요청한 파일이나 조회 범위 등의 정보를 볼 수 있습니다. 이 안내의 외부 링크를 열면 브라우저가 해당 사이트에 접속합니다.

## PC에 남는 자료

- 저장 위치로 선택한 폴더에 결과물과 처리 내역을 기록합니다. **공유 전** `report.json`의 파일명·절대 경로와 FITS 헤더의 관측자 이름·좌표·촬영 시각 등 원본에서 이어진 정보를 확인하세요. 편집 결과 하나만 보낼 때는 작업 폴더 전체를 공유할 필요가 없습니다.
- Gaia 조회 결과는 기본적으로 `%LOCALAPPDATA%\StarWeave\GaiaDR3`에 보관합니다. 캐시를 지우려면 앱을 닫은 뒤 해당 폴더만 확인해서 삭제하세요. 다음 조회 시 자료를 다시 내려받아야 할 수 있습니다. 별도로 설정한 경우 `STARWEAVE_GAIA_DIR`의 위치를 사용합니다.
- 측광 시 이 PC에 설치된 Siril 센서 자료와 사용자 홈의 `Documents\StarWeave\profiles` 안에 있는 CSV를 찾습니다. CSV 위치는 `STARWEAVE_PROFILE_DIR`로 설정할 수 있습니다.
- 선택 기능인 MCP 서버의 설치와 연결은 별도입니다. 사용할 경우 연결한 클라이언트에 요청, 파일명, 경로와 처리 결과가 전달될 수 있습니다. 클라이언트의 공유·보관 설정을 확인하세요.

## 라이브러리와 이용 조건

외부 라이브러리와 관측 자료에는 각 제공자의 이용 조건이 적용됩니다. 설치 폴더에서 Python 고지는 `runtime\LICENSE.txt`, 패키지별 고지와 메타데이터는 `runtime\Lib\site-packages` 아래의 각 `.dist-info` 폴더에서 확인할 수 있습니다.

**StarWeave는 GNU LGPL을 따르는 Qt, PySide6, Shiboken6 등과 함께 동작합니다.** 사용자는 해당 라이선스에 따라 이 라이브러리를 수정·교체하고, 수정본의 디버깅에 필요한 역공학을 수행할 수 있습니다. 설치 폴더에 [LGPL 3.0](https://www.gnu.org/licenses/lgpl-3.0.html) 원문 `LGPL-3.0.txt`, [GPL 3.0](https://www.gnu.org/licenses/gpl-3.0.html) 원문 `GPL-3.0.txt`, [LGPL 2.1](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html) 원문 `LGPL-2.1.txt`를 함께 제공합니다.

호환 라이브러리를 시험하려면 앱을 닫고 설치 폴더를 복사합니다. 복사본의 `runtime\Lib\site-packages` 아래에서 해당 패키지와 DLL을 같은 Python 버전과 Windows x64에 맞는 호환 빌드로 교체한 뒤 복사본의 `StarWeave.exe`를 실행하세요. Qt는 `PySide6`와 `shiboken6`의 호환 버전 및 플러그인을 함께 확인하세요.

### 구성 요소와 원본 소스

- [Python 3.14.11](https://www.python.org/downloads/release/python-31411/) · PSF 및 포함 구성 요소별 라이선스
- 화면 표시 · [Qt 6.12.1 소스](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/), [PySide6 Essentials 및 Shiboken6 6.12.1 소스](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)와 [Qt 모듈별 고지](https://doc.qt.io/qt-6/licenses-used-in-qt.html)
- RAW 처리 · [rawpy 0.28.0](https://github.com/letmaik/rawpy/releases/tag/v0.28.0)은 MIT, 사용한 [LibRaw 0.22.2](https://github.com/LibRaw/LibRaw/releases/tag/0.22.2)는 LGPL 2.1 고지를 제공합니다.
- 영상 처리 · [OpenCV 및 Python 패키징](https://github.com/opencv/opencv-python)은 Apache 2.0과 MIT 등, [FFmpeg](https://www.ffmpeg.org/download.html)는 LGPL 2.1 등 배포본별 조건이 적용됩니다. `cv2\LICENSE-3RD-PARTY.txt`도 확인하세요.
- 과학 계산과 좌표 · [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [Astropy 8.0.3와 WCSLIB](https://github.com/astropy/astropy/releases/tag/v8.0.3), [astropy-iers-data](https://github.com/astropy/astropy-iers-data), [PyERFA](https://github.com/liberfa/pyerfa). BSD 계열을 비롯해 WCSLIB의 LGPL 3.0과 각 구성 요소의 고지가 적용됩니다.
- 이미지와 설정 파일 · [Pillow](https://github.com/python-pillow/Pillow)는 MIT-CMU와 코덱별 조건, [tifffile](https://github.com/cgohlke/tifffile)은 BSD 3-Clause, [PyYAML](https://github.com/yaml/pyyaml)은 MIT, [packaging](https://github.com/pypa/packaging)은 Apache 2.0 또는 BSD 2-Clause입니다.

## 천문 자료와 색 변환

- [ESA tetra3](https://github.com/esa/tetra3) · Copyright 2019 the European Space Agency, Apache 2.0. 원본 Tetra는 Copyright (c) 2016 brownj4, MIT입니다. 두 고지는 `runtime\Lib\site-packages\tetra3\LICENSE.txt`에 있습니다. 기본 별 패턴 자료는 ESA의 Hipparcos 목록을 바탕으로 tetra3에서 제공합니다.
- Gaia DR3 자료는 [유럽우주국의 Gaia 임무](https://www.cosmos.esa.int/gaia)에서 관측하고 Gaia 데이터 처리·분석 컨소시엄(DPAC)에서 처리했습니다. Gaia 다자 협약 참여 기관을 비롯한 여러 국가 기관이 DPAC을 지원했습니다. 연구에 사용할 때는 [Gaia DR3 인용 안내](https://gea.esac.esa.int/archive/documentation/GDR3/Miscellaneous/sec_credit_and_citation_instructions/)를 확인하세요.
- 분광 자료는 Adrian Knagg-Baugh, Cyril Richard, Cécile Melis, Ian Cass의 [Gaia DR3 기반 Siril 분광 측광 목록](https://doi.org/10.5281/zenodo.17988559)과 [데이터 형식 설명](https://doi.org/10.5281/zenodo.14697486)을 사용합니다.
- 색 변환은 [Wyman, Sloan, Shirley의 CIE 관측자 근사식](https://jcgt.org/published/0002/02/01/)과 [W3C 색 공간 변환 자료](https://www.w3.org/TR/css-color-4/#color-conversion-code)를 참고했습니다.
