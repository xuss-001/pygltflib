"""Scene-aware node hierarchy and world-transform helpers.

The functions in this module operate on :class:`pygltflib.GLTF2` instances but
only rely on their public node/scene attributes, which keeps them independent
from the dataclass declarations in ``pygltflib.types``.
"""

import copy
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union


NodeRef = Union[int, str]
SceneRef = Union[int, str]
Matrix4 = List[List[float]]

_EPSILON = 1e-12
_WORLD_TRANSFORM_TOLERANCE = 1e-9
_UNSET = object()


class GLTFHierarchyError(ValueError):
    """Raised when a requested hierarchy edit cannot be represented legally."""


class GLTFTransformError(GLTFHierarchyError):
    """Raised when a transform cannot be preserved by a hierarchy edit."""


def _identity_matrix() -> Matrix4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _matrix_multiply(left: Matrix4, right: Matrix4) -> Matrix4:
    return [
        [
            sum(left[row][k] * right[k][column] for k in range(4))
            for column in range(4)
        ]
        for row in range(4)
    ]


def _matrix_from_gltf(values: Sequence[float]) -> Matrix4:
    if len(values) != 16:
        raise GLTFTransformError("A glTF node matrix must contain exactly 16 values.")
    if not all(_is_finite(value) for value in values):
        raise GLTFTransformError("A glTF node matrix contains a non-finite value.")
    matrix = [
        [float(values[0]), float(values[4]), float(values[8]), float(values[12])],
        [float(values[1]), float(values[5]), float(values[9]), float(values[13])],
        [float(values[2]), float(values[6]), float(values[10]), float(values[14])],
        [float(values[3]), float(values[7]), float(values[11]), float(values[15])],
    ]
    if any(abs(matrix[3][column]) > _EPSILON for column in range(3)):
        raise GLTFTransformError("A glTF node matrix must be affine.")
    if abs(matrix[3][3] - 1.0) > _EPSILON:
        raise GLTFTransformError("A glTF node matrix must have a homogeneous value of 1.")
    return matrix


def _matrix_to_gltf(matrix: Matrix4) -> List[float]:
    return [
        matrix[0][0],
        matrix[1][0],
        matrix[2][0],
        matrix[3][0],
        matrix[0][1],
        matrix[1][1],
        matrix[2][1],
        matrix[3][1],
        matrix[0][2],
        matrix[1][2],
        matrix[2][2],
        matrix[3][2],
        matrix[0][3],
        matrix[1][3],
        matrix[2][3],
        matrix[3][3],
    ]


def _is_finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _vector(value: Optional[Sequence[float]], length: int, default: Sequence[float], name: str) -> List[float]:
    if value is None:
        result = list(default)
    else:
        if len(value) != length:
            raise GLTFTransformError(f"{name} must contain exactly {length} values.")
        result = [float(item) for item in value]
    if not all(_is_finite(item) for item in result):
        raise GLTFTransformError(f"{name} contains a non-finite value.")
    return result


def _quaternion_matrix(rotation: Sequence[float]) -> Matrix4:
    x, y, z, w = _vector(rotation, 4, (0.0, 0.0, 0.0, 1.0), "rotation")
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length <= _EPSILON:
        raise GLTFTransformError("Node rotation must be a non-zero quaternion.")
    x, y, z, w = x / length, y / length, z / length, w / length

    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), 0.0],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), 0.0],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _local_matrix(node) -> Matrix4:
    has_trs = any(
        getattr(node, attribute, None) is not None
        for attribute in ("translation", "rotation", "scale")
    )
    matrix = getattr(node, "matrix", None)
    if matrix is not None and has_trs:
        raise GLTFTransformError(
            "A node cannot contain both matrix and translation/rotation/scale."
        )
    if matrix is not None:
        return _matrix_from_gltf(matrix)

    translation = _vector(
        getattr(node, "translation", None), 3, (0.0, 0.0, 0.0), "translation"
    )
    scale = _vector(getattr(node, "scale", None), 3, (1.0, 1.0, 1.0), "scale")

    translation_matrix = _identity_matrix()
    translation_matrix[0][3], translation_matrix[1][3], translation_matrix[2][3] = translation
    scale_matrix = _identity_matrix()
    scale_matrix[0][0], scale_matrix[1][1], scale_matrix[2][2] = scale
    return _matrix_multiply(
        _matrix_multiply(translation_matrix, _quaternion_matrix(getattr(node, "rotation", None))),
        scale_matrix,
    )


def _invert_matrix(matrix: Matrix4) -> Matrix4:
    augmented = [
        list(row) + identity_row
        for row, identity_row in zip(matrix, _identity_matrix())
    ]
    scale = max(1.0, max(abs(value) for row in matrix for value in row))
    tolerance = _EPSILON * scale * 16.0

    for column in range(4):
        pivot_row = max(range(column, 4), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) <= tolerance:
            raise GLTFTransformError(
                "The destination parent has a singular world transform; "
                "the node's world transform cannot be preserved."
            )
        if pivot_row != column:
            augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]

        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]
        for row in range(4):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]

    return [row[4:] for row in augmented]


def _matrices_close(left: Matrix4, right: Matrix4) -> bool:
    scale = max(
        1.0,
        max(abs(value) for row in left for value in row),
        max(abs(value) for row in right for value in row),
    )
    tolerance = _WORLD_TRANSFORM_TOLERANCE * scale
    return all(
        abs(left[row][column] - right[row][column]) <= tolerance
        for row in range(4)
        for column in range(4)
    )


def _resolve_scene_index(gltf, scene: Optional[SceneRef] = None) -> int:
    if scene is None:
        if getattr(gltf, "scene", None) is not None:
            scene = gltf.scene
        elif len(getattr(gltf, "scenes", [])) == 1:
            scene = 0
        else:
            raise GLTFHierarchyError(
                "A scene must be specified when the glTF has no default scene "
                "or more than one scene."
            )

    if isinstance(scene, str):
        matches = [
            index
            for index, candidate in enumerate(getattr(gltf, "scenes", []))
            if getattr(candidate, "name", None) == scene
        ]
        if len(matches) != 1:
            raise GLTFHierarchyError(
                f"Expected exactly one scene named {scene!r}, found {len(matches)}."
            )
        return matches[0]

    if isinstance(scene, bool) or not isinstance(scene, int):
        raise GLTFHierarchyError("Scene references must be integer indices or names.")
    if scene < 0:
        scene += len(getattr(gltf, "scenes", []))
    if not 0 <= scene < len(getattr(gltf, "scenes", [])):
        raise GLTFHierarchyError(f"Scene index {scene} is out of range.")
    return scene


def _resolve_node_index(
    gltf, node: Union[NodeRef, object], scene_index: Optional[int] = None
) -> int:
    nodes = getattr(gltf, "nodes", [])
    if isinstance(node, str):
        reachable = (
            None if scene_index is None else _reachable_nodes(gltf, scene_index)
        )
        matches = [
            index
            for index, candidate in enumerate(nodes)
            if getattr(candidate, "name", None) == node
            and (reachable is None or index in reachable)
        ]
        if scene_index is not None and not matches:
            raise GLTFHierarchyError(
                f"Node named {node!r} is not part of scene {scene_index}."
            )
        if len(matches) != 1:
            raise GLTFHierarchyError(
                f"Expected exactly one node named {node!r}, found {len(matches)}."
            )
        return matches[0]

    if isinstance(node, bool):
        raise GLTFHierarchyError("Node references must be integer indices or names.")
    if isinstance(node, int):
        index = node
        if index < 0:
            index += len(nodes)
        if not 0 <= index < len(nodes):
            raise GLTFHierarchyError(f"Node index {node} is out of range.")
        if scene_index is not None:
            reachable = _reachable_nodes(gltf, scene_index)
            if index not in reachable:
                scene_remap = getattr(gltf, "_hierarchy_scene_remaps", {}).get(
                    scene_index, {}
                )
                mapped = scene_remap.get(index)
                if mapped in reachable:
                    return mapped
        return index

    for index, candidate in enumerate(nodes):
        if candidate is node:
            if scene_index is None or index in _reachable_nodes(gltf, scene_index):
                return index
            scene_remap = getattr(gltf, "_hierarchy_scene_remaps", {}).get(
                scene_index, {}
            )
            mapped = scene_remap.get(index)
            if mapped in _reachable_nodes(gltf, scene_index):
                return mapped
            name = getattr(candidate, "name", None)
            if name is not None:
                return _resolve_node_index(gltf, name, scene_index)
            break
    raise GLTFHierarchyError("Node references must be integer indices, names, or node objects.")


def _node_argument(node, node_index):
    if node is None:
        if node_index is None:
            raise TypeError("A node reference is required.")
        return node_index
    if node_index is not None:
        raise TypeError("Specify either node or node_index, not both.")
    return node


def _children(node) -> List[int]:
    return list(getattr(node, "children", None) or [])


def _mutable_children(node) -> List[int]:
    node.children = list(getattr(node, "children", None) or [])
    return node.children


def _mutable_scene_roots(scene) -> List[int]:
    scene.nodes = list(getattr(scene, "nodes", None) or [])
    return scene.nodes


def _validate_node_index(gltf, index: int, context: str = "node") -> None:
    if not 0 <= index < len(getattr(gltf, "nodes", [])):
        raise GLTFHierarchyError(f"{context} index {index} is out of range.")


def _scene_parent_map(gltf, scene_index: int) -> Tuple[List[int], Dict[int, Optional[int]]]:
    """Return DFS order and parent lookup for one scene.

    A valid glTF scene is a tree, so encountering the same node twice is
    rejected rather than silently choosing one parent.
    """

    scene = gltf.scenes[scene_index]
    roots = list(getattr(scene, "nodes", None) or [])
    order: List[int] = []
    parents: Dict[int, Optional[int]] = {}

    for root in roots:
        _validate_node_index(gltf, root, "scene root")

    stack = [(root, None) for root in reversed(roots)]
    while stack:
        index, parent = stack.pop()
        _validate_node_index(gltf, index)
        if index in parents:
            raise GLTFHierarchyError(
                f"Node {index} is reachable more than once in scene {scene_index}; "
                "the scene is not a tree."
            )
        parents[index] = parent
        order.append(index)
        for child in reversed(_children(gltf.nodes[index])):
            stack.append((child, index))

    return order, parents


def _reachable_nodes(gltf, scene_index: int) -> Set[int]:
    scene = gltf.scenes[scene_index]
    reachable: Set[int] = set()
    stack = list(getattr(scene, "nodes", None) or [])
    while stack:
        index = stack.pop()
        _validate_node_index(gltf, index)
        if index in reachable:
            continue
        reachable.add(index)
        stack.extend(_children(gltf.nodes[index]))
    return reachable


def _other_scene_nodes(gltf, scene_index: int) -> Set[int]:
    result: Set[int] = set()
    for index in range(len(getattr(gltf, "scenes", []))):
        if index != scene_index:
            result.update(_reachable_nodes(gltf, index))
    return result


def _world_transform(
    gltf,
    node_index: int,
    parents: Dict[int, Optional[int]],
    cache: Optional[Dict[int, Matrix4]] = None,
) -> Matrix4:
    if node_index not in parents:
        raise GLTFHierarchyError(f"Node {node_index} is not part of the selected scene.")
    if cache is None:
        cache = {}

    chain: List[int] = []
    current: Optional[int] = node_index
    while current is not None and current not in cache:
        chain.append(current)
        current = parents[current]

    while chain:
        index = chain.pop()
        parent = parents[index]
        local = _local_matrix(gltf.nodes[index])
        cache[index] = local if parent is None else _matrix_multiply(cache[parent], local)
    return cache[node_index]


def _world_transforms(gltf, scene_index: int) -> Tuple[List[int], Dict[int, Optional[int]], Dict[int, Matrix4]]:
    order, parents = _scene_parent_map(gltf, scene_index)
    cache: Dict[int, Matrix4] = {}
    for index in order:
        _world_transform(gltf, index, parents, cache)
    return order, parents, cache


def _resolve_mapping(mapping: Dict[int, int], index: int) -> int:
    seen: Set[int] = set()
    while index in mapping:
        if index in seen:
            raise GLTFHierarchyError("Internal hierarchy remapping cycle.")
        seen.add(index)
        index = mapping[index]
    return index


def _ensure_scene_local(
    gltf,
    scene_index: int,
    shared: Set[int],
    parents: Dict[int, Optional[int]],
    remapped: Dict[int, int],
    index: int,
) -> int:
    """Return a node index that may be mutated without changing other scenes.

    Shared nodes are cloned just-in-time. If the clone's parent is also
    shared, that parent is cloned first, recursively, so only the selected
    scene's path observes the edit.
    """

    index = _resolve_mapping(remapped, index)
    if index not in shared:
        return index
    if index not in parents:
        raise GLTFHierarchyError(f"Node {index} is not part of the selected scene.")

    parent = parents[index]
    safe_parent = (
        None
        if parent is None
        else _ensure_scene_local(gltf, scene_index, shared, parents, remapped, parent)
    )

    clone_index = len(gltf.nodes)
    gltf.nodes.append(copy.deepcopy(gltf.nodes[index]))
    parents[clone_index] = safe_parent

    clone = gltf.nodes[clone_index]
    for child in _children(clone):
        if parents.get(child) == index:
            parents[child] = clone_index

    if safe_parent is None:
        scene_roots = _mutable_scene_roots(gltf.scenes[scene_index])
        occurrences = [position for position, value in enumerate(scene_roots) if value == index]
        if len(occurrences) != 1:
            raise GLTFHierarchyError(
                f"Scene root {index} is referenced {len(occurrences)} times; "
                "the scene is not a tree."
            )
        scene_roots[occurrences[0]] = clone_index
    else:
        parent_children = _mutable_children(gltf.nodes[safe_parent])
        occurrences = [
            position for position, value in enumerate(parent_children) if value == index
        ]
        if len(occurrences) != 1:
            raise GLTFHierarchyError(
                f"Node {index} has {len(occurrences)} parent links in the selected scene."
            )
        parent_children[occurrences[0]] = clone_index

    parents.pop(index, None)
    remapped[index] = clone_index
    return clone_index


def _subtree_nodes(gltf, node_index: int) -> Set[int]:
    result: Set[int] = set()
    stack = [node_index]
    while stack:
        index = stack.pop()
        _validate_node_index(gltf, index)
        if index in result:
            continue
        result.add(index)
        stack.extend(_children(gltf.nodes[index]))
    return result


def _has_animation_or_skinning(gltf) -> bool:
    if getattr(gltf, "animations", None) or getattr(gltf, "skins", None):
        return True
    return any(getattr(node, "skin", None) is not None for node in getattr(gltf, "nodes", []))


def _assert_world_transforms_preserved(
    gltf,
    scene_index: int,
    before: Dict[int, Matrix4],
    remapped: Dict[int, int],
) -> None:
    _, parents, after = _world_transforms(gltf, scene_index)
    for old_index, old_world in before.items():
        current_index = _resolve_mapping(remapped, old_index)
        if current_index not in parents:
            raise GLTFHierarchyError(
                f"Node {old_index} became unreachable while rearranging the scene."
            )
        if not _matrices_close(old_world, after[current_index]):
            raise GLTFHierarchyError(
                f"World transform for node {old_index} could not be preserved."
            )


def _store_scene_remap(gltf, scene_index: int, remapped: Dict[int, int]) -> None:
    all_remaps = dict(getattr(gltf, "_hierarchy_scene_remaps", {}))
    scene_remap = dict(all_remaps.get(scene_index, {}))
    for old_index in set(scene_remap) | set(remapped):
        starting_index = scene_remap.get(old_index, old_index)
        scene_remap[old_index] = _resolve_mapping(remapped, starting_index)
    all_remaps[scene_index] = scene_remap
    gltf._hierarchy_scene_remaps = all_remaps


def _world_matrix_for_node(gltf, scene_index: int, node_index: int) -> Matrix4:
    _, parents, cache = _world_transforms(gltf, scene_index)
    if node_index not in parents:
        raise GLTFHierarchyError(f"Node {node_index} is not part of the selected scene.")
    return cache[node_index]


def get_scene_nodes(gltf, scene_index: Optional[SceneRef] = None, *, scene: Optional[SceneRef] = None) -> List[int]:
    """Return node indices in depth-first hierarchy order for a scene."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    order, _ = _scene_parent_map(gltf, scene_index)
    return order


def get_node_parent(
    gltf,
    node: Union[NodeRef, object] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    node_index: Optional[NodeRef] = None,
) -> Optional[int]:
    """Return a node's parent index in a scene, or ``None`` for a root node."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    node = _node_argument(node, node_index)
    node_index = _resolve_node_index(gltf, node, scene_index)
    _, parents = _scene_parent_map(gltf, scene_index)
    if node_index not in parents:
        raise GLTFHierarchyError(f"Node {node_index} is not part of scene {scene_index}.")
    return parents[node_index]


def get_node_ancestors(
    gltf,
    node: Union[NodeRef, object] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    include_self: bool = False,
    node_index: Optional[NodeRef] = None,
) -> List[int]:
    """Return ancestors from the scene root down to the node's direct parent."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    node = _node_argument(node, node_index)
    node_index = _resolve_node_index(gltf, node, scene_index)
    _, parents = _scene_parent_map(gltf, scene_index)
    if node_index not in parents:
        raise GLTFHierarchyError(f"Node {node_index} is not part of scene {scene_index}.")

    result: List[int] = []
    current = parents[node_index]
    while current is not None:
        result.append(current)
        current = parents[current]
    result.reverse()
    if include_self:
        result.append(node_index)
    return result


def get_world_transform(
    gltf,
    node: Union[NodeRef, object] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    node_index: Optional[NodeRef] = None,
) -> List[float]:
    """Return a node's world matrix as a column-major glTF 16-value list."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    node = _node_argument(node, node_index)
    node_index = _resolve_node_index(gltf, node, scene_index)
    return _matrix_to_gltf(_world_matrix_for_node(gltf, scene_index, node_index))


def get_world_transforms(
    gltf, scene_index: Optional[SceneRef] = None, *, scene: Optional[SceneRef] = None
) -> Dict[int, List[float]]:
    """Return every node's world matrix in the requested scene."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    order, _, cache = _world_transforms(gltf, scene_index)
    return {index: _matrix_to_gltf(cache[index]) for index in order}


def get_scene_hierarchy(
    gltf, scene_index: Optional[SceneRef] = None, *, scene: Optional[SceneRef] = None
) -> Dict[str, object]:
    """Return a nested, JSON-friendly description of a scene's node tree.

    Each tree entry contains ``node``, ``name``, ``parent``,
    ``world_transform`` (column-major glTF matrix), and ``children``.
    """

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    scene_object = gltf.scenes[scene_index]
    _, parents, cache = _world_transforms(gltf, scene_index)

    def build(index: int) -> Dict[str, object]:
        node = gltf.nodes[index]
        return {
            "node": index,
            "name": getattr(node, "name", None),
            "parent": parents[index],
            "world_transform": _matrix_to_gltf(cache[index]),
            "children": [build(child) for child in _children(node)],
        }

    return {
        "scene": scene_index,
        "name": getattr(scene_object, "name", None),
        "roots": [build(root) for root in (getattr(scene_object, "nodes", None) or [])],
    }


def get_node_hierarchy(
    gltf,
    node: Union[NodeRef, object] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    node_index: Optional[NodeRef] = None,
) -> Dict[str, object]:
    """Return one node's ancestors, world transform, and direct children."""

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    node = _node_argument(node, node_index)
    node_index = _resolve_node_index(gltf, node, scene_index)
    _, parents, cache = _world_transforms(gltf, scene_index)
    if node_index not in parents:
        raise GLTFHierarchyError(f"Node {node_index} is not part of scene {scene_index}.")
    node = gltf.nodes[node_index]
    ancestors = get_node_ancestors(gltf, node_index, scene_index=scene_index)
    return {
        "scene": scene_index,
        "node": node_index,
        "name": getattr(node, "name", None),
        "parent": parents[node_index],
        "ancestors": ancestors,
        "ancestor_names": [getattr(gltf.nodes[index], "name", None) for index in ancestors],
        "world_transform": _matrix_to_gltf(cache[node_index]),
        "children": _children(node),
    }


def reparent_node(
    gltf,
    node: Union[NodeRef, object] = None,
    new_parent: Optional[Union[NodeRef, object]] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    node_index: Optional[NodeRef] = None,
    new_parent_index: Optional[NodeRef] = _UNSET,
) -> object:
    """Return a copy of ``gltf`` with ``node`` moved and its world transform kept.

    ``new_parent=None`` promotes the node (with all descendants) to a scene
    root. Node indices that are not shared with another scene are preserved.
    Shared nodes and any shared ancestor links needed by the selected scene
    are cloned so other scenes remain untouched.
    """

    scene_index = _resolve_scene_index(gltf, scene_index if scene is None else scene)
    node = _node_argument(node, node_index)
    if new_parent_index is not _UNSET:
        if new_parent is not None:
            raise TypeError(
                "Specify either new_parent or new_parent_index, not both."
            )
        new_parent = new_parent_index
    node_index = _resolve_node_index(gltf, node, scene_index)
    new_parent_index = (
        None
        if new_parent is None
        else _resolve_node_index(gltf, new_parent, scene_index)
    )

    if _has_animation_or_skinning(gltf):
        raise GLTFHierarchyError(
            "Reparenting animated or skinned assets is not supported because "
            "node transforms are baked by this operation."
        )

    before_order, before_parents, before_world = _world_transforms(gltf, scene_index)
    if node_index not in before_parents:
        raise GLTFHierarchyError(
            f"Node {node_index} is not part of scene {scene_index}."
        )

    old_parent_index = before_parents[node_index]
    if new_parent_index == old_parent_index:
        return copy.deepcopy(gltf)
    if new_parent_index == node_index:
        raise GLTFHierarchyError("A node cannot be parented to itself.")

    if new_parent_index is not None and new_parent_index not in before_parents:
        raise GLTFHierarchyError(
            f"Destination parent {new_parent_index} is not part of scene {scene_index}."
        )
    if new_parent_index is not None and new_parent_index in _subtree_nodes(gltf, node_index):
        raise GLTFHierarchyError(
            "The destination parent is the node itself or one of its descendants; "
            "this would create a cycle."
        )

    old_world = before_world[node_index]
    if new_parent_index is None:
        new_parent_world = _identity_matrix()
    else:
        new_parent_world = before_world[new_parent_index]
    new_local = _matrix_multiply(_invert_matrix(new_parent_world), old_world)

    result = copy.deepcopy(gltf)
    shared = _other_scene_nodes(gltf, scene_index)
    _, parents, _ = _world_transforms(result, scene_index)
    remapped: Dict[int, int] = {}

    current_node = _ensure_scene_local(
        result, scene_index, shared, parents, remapped, node_index
    )
    current_old_parent = parents[current_node]

    if current_old_parent is None:
        scene_roots = _mutable_scene_roots(result.scenes[scene_index])
        occurrences = [position for position, value in enumerate(scene_roots) if value == current_node]
        if len(occurrences) != 1:
            raise GLTFHierarchyError(
                f"Scene root {current_node} is referenced {len(occurrences)} times; "
                "the scene is not a tree."
            )
        scene_roots.pop(occurrences[0])
        parents.pop(current_node, None)
    else:
        safe_old_parent = _ensure_scene_local(
            result, scene_index, shared, parents, remapped, current_old_parent
        )
        current_old_parent = parents[current_node]
        if current_old_parent != safe_old_parent:
            raise GLTFHierarchyError("Unable to isolate the node's current parent.")
        old_children = _mutable_children(result.nodes[safe_old_parent])
        occurrences = [position for position, value in enumerate(old_children) if value == current_node]
        if len(occurrences) != 1:
            raise GLTFHierarchyError(
                f"Node {current_node} has {len(occurrences)} parent links in the selected scene."
            )
        old_children.pop(occurrences[0])
        parents.pop(current_node, None)

    if new_parent_index is None:
        _mutable_scene_roots(result.scenes[scene_index]).append(current_node)
        parents[current_node] = None
    else:
        safe_new_parent = _ensure_scene_local(
            result, scene_index, shared, parents, remapped, new_parent_index
        )
        if current_node in _children(result.nodes[safe_new_parent]):
            raise GLTFHierarchyError(
                "The selected node is already a child of the destination parent."
            )
        _mutable_children(result.nodes[safe_new_parent]).append(current_node)
        parents[current_node] = safe_new_parent

    moved_node = result.nodes[current_node]
    moved_node.matrix = _matrix_to_gltf(new_local)
    moved_node.translation = None
    moved_node.rotation = None
    moved_node.scale = None

    _assert_world_transforms_preserved(
        result,
        scene_index,
        {index: before_world[index] for index in before_order},
        remapped,
    )
    _store_scene_remap(result, scene_index, remapped)
    return result


def make_node_scene_root(
    gltf,
    node: Union[NodeRef, object] = None,
    scene_index: Optional[SceneRef] = None,
    *,
    scene: Optional[SceneRef] = None,
    node_index: Optional[NodeRef] = None,
) -> object:
    """Return a copy with ``node`` and its subtree promoted to a scene root."""

    return reparent_node(
        gltf, node, None, scene_index, scene=scene, node_index=node_index
    )


def decompose_world_transform(matrix: Sequence[float]) -> Dict[str, List[float]]:
    """Split a column-major glTF matrix into position, orientation, and scale.

    Orientation is returned as the normalized 3x3 basis in row-major order.
    Scale is the length of each basis column. This intentionally reports the
    matrix basis rather than forcing a TRS decomposition that may not exist
    for sheared transforms.
    """

    matrix_rows = _matrix_from_gltf(matrix)
    position = [matrix_rows[0][3], matrix_rows[1][3], matrix_rows[2][3]]
    columns = [
        [matrix_rows[0][column], matrix_rows[1][column], matrix_rows[2][column]]
        for column in range(3)
    ]
    scale = [math.sqrt(sum(value * value for value in column)) for column in columns]
    orientation: List[float] = []
    for column_index, column in enumerate(columns):
        length = scale[column_index]
        normalized = (
            [value / length for value in column]
            if length > _EPSILON
            else [1.0 if row == column_index else 0.0 for row in range(3)]
        )
        orientation.extend(normalized)
    return {
        "position": position,
        "orientation": orientation,
        "scale": scale,
    }


# Common spellings kept as aliases for discoverability and compatibility.
get_scene_node_hierarchy = get_scene_hierarchy
get_scene_node_tree = get_scene_hierarchy
get_node_world_transform = get_world_transform
get_world_matrices = get_world_transforms
reparent = reparent_node
move_node = reparent_node
set_node_parent = reparent_node
promote_node_to_root = make_node_scene_root
