# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

import ast
import re
from importlib.util import resolve_name
from pathlib import Path

from mkdocs.config.defaults import MkDocsConfig

ROOT = Path(__file__).resolve().parents[1]
LEGAL_PAGES = ("license.md", "license.zh.md", "license-faq.md", "license-faq.zh.md", "privacy.md", "privacy.zh.md")
LEGAL_LINK = re.compile(r"\]\(((?:license(?:-faq)?|privacy)(?:\.zh)?\.md)(#[^)]*)?\)")


def _api_definition(module: str, name: str) -> tuple[str, ast.FunctionDef | ast.ClassDef]:
    module_path = ROOT.joinpath(*module.split("."))
    source = module_path.with_suffix(".py")
    if not source.is_file():
        source = module_path / "__init__.py"
    package = module if source.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return f"{module}.{name}", node
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    target = resolve_name("." * node.level + (node.module or ""), package)
                    return _api_definition(target, alias.name)
    raise ValueError(f"No source definition found for {module}.{name}")


def on_pre_build(config: MkDocsConfig) -> None:
    tree = ast.parse((ROOT / "oops" / "__init__.py").read_text(encoding="utf-8"))
    exports = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    )
    references = ["::: oops\n    options:\n        members: false\n        show_root_heading: false"]
    for name in exports:
        if name.startswith("_"):
            continue
        path, definition = _api_definition("oops", name)
        reference = f"::: {path}"
        if (
            isinstance(definition, ast.ClassDef)
            and definition.bases
            and not any(isinstance(member, ast.FunctionDef) and member.name == "__init__" for member in definition.body)
        ):
            reference += (
                "\n    options:\n        docstring_options:\n"
                "            returns_multiple_items: false\n            warn_unknown_params: false"
            )
        references.append(reference)
    api = "# API\n\n" + "\n\n".join(references)
    pages = {
        "index.md": LEGAL_LINK.sub(r"](about/\1\2)", (ROOT / "README.md").read_text(encoding="utf-8")),
        "index.zh.md": LEGAL_LINK.sub(r"](about/\1\2)", (ROOT / "README.zh.md").read_text(encoding="utf-8")),
        "api.md": api + "\n",
    }
    for name in LEGAL_PAGES:
        pages[f"about/{name}"] = (ROOT / name).read_text(encoding="utf-8")
    for name, content in pages.items():
        destination = Path(config.docs_dir) / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.read_text(encoding="utf-8") != content:
            destination.write_text(content, encoding="utf-8")
