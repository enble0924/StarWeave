import sys


def main():
    try:
        from .gui import run
        return run()
    except Exception as error:
        # pythonw has no console to display startup/import errors.
        if sys.platform != "win32" or sys.stderr is not None:
            raise
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None,
            f"StarWeave를 시작할 수 없습니다.\n\n{type(error).__name__}  {error}\n\n"
            "설치 폴더에 실행 파일과 필수 라이브러리가 모두 있는지 확인하세요.",
            "StarWeave", 0x10,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
