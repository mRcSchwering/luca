from pathlib import Path

from src.util.mixins import StateMixin


class _A(StateMixin):
    def __init__(self, m: "_A | None" = None) -> None:
        self.a = 1
        self.b = 1.1
        self.c = "asd"
        self.m = m
        self.x = lambda d: d + 1

    def reset(self) -> None:
        self.a = 0
        self.b = 0.0
        self.c = ""
        if self.m is not None:
            self.m.reset()


class _B(_A):
    pass


def test_saving_loading_state_mixin(tmp_path: Path) -> None:
    a = _A()
    a.save_state(tmp_path)
    a.reset()

    a.load_state(tmp_path)
    assert a.a == 1
    assert a.b == 1.1
    assert a.c == "asd"
    assert a.m is None

    b = _B(m=a)
    b.save_state(tmp_path)
    b.reset()

    b.load_state(tmp_path)
    assert b.a == 1
    assert b.b == 1.1
    assert b.c == "asd"
    assert b.m is a
