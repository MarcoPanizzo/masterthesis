"""Tree-sitter based extraction of changed Java methods."""
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from .contracts import ExtractedMethod


class JavaMethodExtractor:
    extensions = {".java"}
    type_declarations = {
        "annotation_type_declaration",
        "class_declaration",
        "enum_declaration",
        "interface_declaration",
        "record_declaration",
    }

    def __init__(self) -> None:
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_java
        except ImportError as exc:
            raise RuntimeError("Java extraction requires tree-sitter and tree-sitter-java") from exc
        language = Language(tree_sitter_java.language())
        self.parser = Parser(language)

    def extract(self, repo: Path, changed: dict[str, set[int]]) -> tuple[list[ExtractedMethod], list[str]]:
        methods: list[ExtractedMethod] = []
        warnings: list[str] = []
        for relative, lines in sorted(changed.items()):
            path = repo / relative
            if path.suffix.lower() not in self.extensions or not path.is_file():
                continue
            source = path.read_bytes()
            tree = self.parser.parse(source)
            if tree.root_node.has_error:
                warnings.append(f"{relative}: syntax tree contains errors; valid methods were retained")
            methods.extend(self._walk(relative, source, tree.root_node, lines))
        return methods, warnings

    def _walk(self, path: str, source: bytes, root, changed_lines: set[int]) -> Iterable[ExtractedMethod]:
        stack = [root]
        node_types = {"method_declaration", "constructor_declaration"}
        while stack:
            node = stack.pop()
            if node.type in node_types:
                start, end = node.start_point[0] + 1, node.end_point[0] + 1
                overlap = sorted(line for line in changed_lines if start <= line <= end)
                if overlap:
                    name_node = node.child_by_field_name("name")
                    name = source[name_node.start_byte:name_node.end_byte].decode("utf-8", "replace") if name_node else "<anonymous>"
                    code = source[node.start_byte:node.end_byte].decode("utf-8", "replace")
                    signature = self._signature(node, source, name)
                    identity = f"{path}\0{signature}\0{start}\0{end}".encode()
                    yield ExtractedMethod(
                        sha256(identity).hexdigest(), path, "java", name, start,
                        end, overlap, code, len(code), signature
                    )
                continue
            stack.extend(reversed(node.children))

    def _signature(self, node, source: bytes, method_name: str) -> str:
        enclosing_types = []
        parent = node.parent
        while parent is not None:
            if parent.type in self.type_declarations:
                name_node = parent.child_by_field_name("name")
                if name_node is not None:
                    enclosing_types.append(self._text(source, name_node))
            parent = parent.parent
        owner = ".".join(reversed(enclosing_types)) or "<top-level>"

        parameter_types = []
        parameters = node.child_by_field_name("parameters")
        if parameters is not None:
            for parameter in parameters.named_children:
                type_node = parameter.child_by_field_name("type")
                if type_node is None:
                    continue
                parameter_type = self._normalize_type(self._text(source, type_node))
                dimensions = parameter.child_by_field_name("dimensions")
                if dimensions is not None:
                    parameter_type += self._normalize_type(self._text(source, dimensions))
                if parameter.type == "spread_parameter":
                    parameter_type += "..."
                parameter_types.append(parameter_type)
        return f"{owner}#{method_name}({','.join(parameter_types)})"

    @staticmethod
    def _text(source: bytes, node) -> str:
        return source[node.start_byte:node.end_byte].decode("utf-8", "replace")

    @staticmethod
    def _normalize_type(value: str) -> str:
        return "".join(value.split())
