import json
from pathlib import Path


class StateMixin:
    """Adds saving/loading states"""

    def _get_file(self, statedir: Path) -> Path:
        return statedir / f"{type(self).__name__}.json"

    def _get_simple_attrs(self) -> list[str]:
        types = (int, float, str)
        return [d for d in dir(self) if isinstance(getattr(self, d), types) and d[:2] != "__"]

    def _get_mixin_attrs(self) -> list[str]:
        # NOTE: lists/tuples/dicts of StateMixin are not saved / must be stateless
        return [d for d in dir(self) if isinstance(getattr(self, d), StateMixin) and d[:2] != "__"]

    def save_state(self, statedir: Path) -> None:
        for attr in self._get_mixin_attrs():
            getattr(self, attr).save_state(statedir=statedir)

        file = self._get_file(statedir)
        simple_attrs = self._get_simple_attrs()
        data = {d: getattr(self, d) for d in simple_attrs}

        statedir.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))

    def load_state(self, statedir: Path) -> None:
        for attr in self._get_mixin_attrs():
            getattr(self, attr).load_state(statedir=statedir)

        file = self._get_file(statedir)
        simple_attrs = self._get_simple_attrs()
        data = json.loads(file.read_text())
        for attr in simple_attrs:
            setattr(self, attr, data[attr])
