"""Entry point used by the project run.sh."""
import sys

from .main import main

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        raise SystemExit(1)
