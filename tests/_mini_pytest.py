"""Tiny stand-in so the tests run with plain `python tests/<file>.py` when
pytest isn't installed. With pytest installed, the real one is used."""
import contextlib
import sys
import traceback


class _Mark:
    @staticmethod
    def parametrize(names, values):
        def deco(fn):
            fn._params = values
            return fn
        return deco


mark = _Mark()


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def main(args=None):
    """Same entry point as pytest.main, so test files need not care which is loaded."""
    run(vars(sys.modules["__main__"]))


def run(namespace):
    failed = passed = 0
    for name, fn in list(namespace.items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        for args in getattr(fn, "_params", [()]):
            args = args if isinstance(args, tuple) else (args,)
            try:
                fn(*args)
                passed += 1
            except Exception:
                failed += 1
                print(f"FAIL {name}{args}")
                traceback.print_exc()
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
