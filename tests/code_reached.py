"""The project's code that given functions can reach, read from the sources: for
the tests of lists of files that must hold all of it. A name reached through an
object (other than a module) or a string is not seen."""
import ast
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef


def file_of(module):
    path = ROOT.joinpath(*module.split("."))
    return next((found for found in (path.with_suffix(".py"), path / "__init__.py") if found.is_file()), None)


def _imports(tree):
    """{name used here: (module of the project, name in it or None for the module)}"""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update({alias.asname: (alias.name, None) for alias in node.names if alias.asname and file_of(alias.name)})
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                inner = f"{node.module}.{alias.name}"
                if file_of(inner):
                    found[alias.asname or alias.name] = inner, None
                elif file_of(node.module):
                    found[alias.asname or alias.name] = node.module, alias.name
    return found


@lru_cache
def _module(name):
    """(what defines each name, the imports outside its functions)"""
    body, defined = ast.parse(file_of(name).read_text(encoding="utf-8")).body, {}
    for node in body:
        names = [node.name] if isinstance(node, OWN) else [
            part.id for part in ast.walk(node) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)]
        for one in names:
            defined.setdefault(one, []).append(node)
    return defined, _imports(ast.Module([node for node in body if not isinstance(node, OWN)], []))


def _used(node, module):
    """(module, name) of everything the project defines that this code names."""
    defined, outside = _module(module)
    known = {**outside, **_imports(node)}
    for part in ast.walk(node):
        if isinstance(part, ast.Attribute) and isinstance(part.value, ast.Name):
            place = known.get(part.value.id)
            if place and place[1] is None:
                yield place[0], part.attr
        elif isinstance(part, ast.Name):
            place = known.get(part.id)
            if place and place[1]:
                yield place
            elif part.id in defined:
                yield module, part.id


def files(*starts):
    """The files, from the root of the project, with code reached from these functions."""
    waiting, seen = [(start.__module__, start.__name__) for start in starts], set()
    while waiting:
        module, name = waiting.pop()
        if (module, name) in seen:
            continue
        seen.add((module, name))
        defined, outside = _module(module)
        if name in defined:
            for node in defined[name]:
                waiting += _used(node, module)
        elif outside.get(name, (None, None))[1]:        # passed on by a module that only imports it
            waiting.append(outside[name])
    return {str(file_of(module).relative_to(ROOT)) for module, _name in seen}
