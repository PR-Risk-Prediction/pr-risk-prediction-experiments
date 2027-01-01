"""A Java file as tree-sitter reads it: does it parse, where its methods are, and which whole lines can be moved."""
from dataclasses import dataclass
from functools import cached_property

import tree_sitter
import tree_sitter_java

PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_java.language()))
# Where a line sits: in a method that both versions have, among the imports, or anywhere else outside methods (fields,
# and whole methods that only one version has).
STATEMENT, IMPORT, MEMBER = "statement", "import", "member"
METHODS = {"method_declaration", "constructor_declaration", "compact_constructor_declaration"}
# Nodes whose children are whole statements, or whole members of a type.
BLOCKS = {"block", "constructor_body", "switch_block_statement_group"}
BODIES = {"class_body", "interface_body", "enum_body_declarations"}
# Not copied and not taken out: a type brings its own methods, a copied constructor needs the class's name, and a switch
# label is not a statement.
LEFT_ALONE = {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration",
              "annotation_type_declaration", "constructor_declaration", "compact_constructor_declaration",
              "static_initializer", "switch_label", "explicit_constructor_invocation"}


@dataclass(frozen=True)
class Method:
    signature: str
    first: int                  # its lines, from 1
    last: int
    start: int                  # its bytes
    end: int


@dataclass(frozen=True)
class Unit:
    """Whole lines of a file that can be taken out, or copied elsewhere, and leave a file that still parses."""

    first: int                  # from 1
    last: int                   # included
    place: str
    lines: int                  # without the blank ones
    method: str | None          # the innermost method around it, by signature
    name: str | None = None     # a method's own name: a copy of it gets another one


def nodes_of(root):
    """Every node, each one before its children."""
    waiting = [root]
    while waiting:
        node = waiting.pop()
        yield node
        waiting.extend(reversed(node.children))


class Java:
    def __init__(self, text):
        self.source = text.encode("utf-8")
        self.root = PARSER.parse(self.source).root_node

    @cached_property
    def errors(self):
        """How many places the parser could not read."""
        return sum(node.is_error or node.is_missing for node in nodes_of(self.root)) if self.root.has_error else 0

    def reads_as_well_as(self, other):
        return self.errors <= other.errors

    def text_of(self, node):
        return self.source[node.start_byte:node.end_byte].decode("utf-8", "replace")

    @cached_property
    def methods(self):
        """The methods and constructors of the file's types. Those of classes inside a method belong to that method."""
        found, waiting = [], [(self.root, "")]
        while waiting:
            node, inside = waiting.pop()
            if node.type in METHODS:
                name, takes = node.child_by_field_name("name"), node.child_by_field_name("parameters")
                types = [] if takes is None else [self.text_of(p.child_by_field_name("type") or p)
                                                  for p in takes.named_children if "comment" not in p.type]
                found.append(Method(f"{inside}{self.text_of(name)}({','.join(types)})", node.start_point[0] + 1,
                                    node.end_point[0] + 1, node.start_byte, node.end_byte))
                continue
            name = node.child_by_field_name("name") if node.type.endswith("_declaration") else None
            inside += self.text_of(name) + "." if name is not None and node.type != "field_declaration" else ""
            waiting.extend((child, inside) for child in reversed(node.named_children))
        return found

    def around(self, start, end):
        """The innermost method around these bytes."""
        found = [m for m in self.methods if m.start <= start and end <= m.end]
        return min(found, key=lambda m: m.end - m.start).signature if found else None

    def units(self):
        """The statements, imports, fields and methods that fill their lines alone."""
        lines, found = self.source.decode("utf-8").split("\n"), []
        for parent in nodes_of(self.root):
            if parent.type not in BLOCKS and parent.type not in BODIES and parent.type != "program":
                continue
            for node in parent.children:
                if not node.is_named or node.has_error or node.type in LEFT_ALONE:
                    continue
                if parent.type == "program" and node.type != "import_declaration":
                    continue
                before = self.source[self.source.rfind(b"\n", 0, node.start_byte) + 1:node.start_byte]
                stop = self.source.find(b"\n", node.end_byte)
                after = self.source[node.end_byte:stop if stop >= 0 else len(self.source)].strip()
                if before.strip() or (after and not after.startswith(b"//")):
                    continue
                first, last = node.start_point[0] + 1, node.end_point[0] + 1
                if last > first and node.end_point[1] == 0:         # a line comment may end at the next line's start
                    last -= 1
                method = self.around(parent.start_byte, parent.end_byte)
                if (parent.type in BLOCKS) != (method is not None):
                    continue                                        # of an initializer, or of a class in a method
                place = STATEMENT if method else IMPORT if parent.type == "program" else MEMBER
                name = node.child_by_field_name("name") if node.type == "method_declaration" else None
                size = sum(bool(line.strip()) for line in lines[first - 1:last])
                if size:
                    found.append(Unit(first, last, place, size, method, None if name is None else self.text_of(name)))
        return found
