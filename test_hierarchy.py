import copy
import math

import pytest

from pygltflib import (
    GLTF2,
    GLTFHierarchyError,
    GLTFTransformError,
    Mesh,
    Node,
    Primitive,
    Scene,
    decompose_world_transform,
)


def rotation_y(degrees):
    half_angle = math.radians(degrees) / 2.0
    return [0.0, math.sin(half_angle), 0.0, math.cos(half_angle)]


def assert_matrices_close(left, right, tolerance=1e-8):
    assert len(left) == len(right) == 16
    scale = max(1.0, *(abs(value) for value in left), *(abs(value) for value in right))
    assert max(abs(a - b) for a, b in zip(left, right)) <= tolerance * scale


def node_by_name(gltf, name, scene_index):
    matches = [
        index
        for index in gltf.get_scene_nodes(scene_index)
        if gltf.nodes[index].name == name
    ]
    assert len(matches) == 1
    return matches[0]


def nested_scene():
    return GLTF2(
        scene=0,
        scenes=[Scene(name="main", nodes=[0])],
        meshes=[Mesh(primitives=[Primitive()])],
        nodes=[
            Node(
                name="root",
                translation=[1.0, 2.0, 3.0],
                rotation=rotation_y(90),
                scale=[2.0, 2.0, 2.0],
                mesh=0,
                children=[1],
            ),
            Node(name="middle", translation=[0.0, 1.0, 0.0], children=[2]),
            Node(name="leaf", translation=[0.0, 0.0, 4.0], scale=[0.5, 0.5, 0.5]),
        ],
    )


def test_query_hierarchy_ancestors_and_world_transforms():
    gltf = nested_scene()

    assert gltf.get_scene_nodes() == [0, 1, 2]
    assert gltf.get_node_parent("leaf") == 1
    assert gltf.get_node_ancestors("leaf") == [0, 1]
    assert gltf.get_node_ancestors("leaf", include_self=True) == [0, 1, 2]

    hierarchy = gltf.get_scene_hierarchy()
    assert hierarchy["scene"] == 0
    assert hierarchy["roots"][0]["node"] == 0
    assert hierarchy["roots"][0]["children"][0]["node"] == 1
    assert hierarchy["roots"][0]["children"][0]["children"][0]["node"] == 2

    node_hierarchy = gltf.get_node_hierarchy("leaf")
    assert node_hierarchy["ancestors"] == [0, 1]
    assert node_hierarchy["ancestor_names"] == ["root", "middle"]

    world = gltf.get_world_transform("leaf")
    assert world == gltf.get_world_transforms(0)[2]
    components = decompose_world_transform(world)
    assert components["position"] == pytest.approx([9.0, 4.0, 3.0])
    assert components["scale"] == pytest.approx([1.0, 1.0, 1.0])


def test_reparent_leaf_preserves_all_world_transforms_and_original():
    gltf = nested_scene()
    original_json = gltf.to_json()
    original_children = list(gltf.nodes[1].children)
    original_leaf = copy.deepcopy(gltf.nodes[2].__dict__)
    before = gltf.get_world_transforms(0)
    leaf_before = decompose_world_transform(before[2])

    adjusted = gltf.reparent_node("leaf", "root")

    assert adjusted is not gltf
    assert gltf.to_json() == original_json
    assert gltf.nodes[1].children == original_children
    assert gltf.nodes[2].__dict__ == original_leaf
    assert adjusted.nodes[1].children == []
    assert adjusted.nodes[0].children == [1, 2]

    after = adjusted.get_world_transforms(0)
    for node_index in before:
        assert_matrices_close(before[node_index], after[node_index])

    leaf_after = decompose_world_transform(after[2])
    for key in ("position", "orientation", "scale"):
        assert leaf_after[key] == pytest.approx(leaf_before[key])


def test_make_subtree_scene_root_preserves_all_world_transforms():
    gltf = nested_scene()
    before = gltf.get_world_transforms(0)

    adjusted = gltf.make_scene_root("middle")

    assert adjusted.scenes[0].nodes == [0, 1]
    assert adjusted.nodes[0].children == []
    assert adjusted.nodes[1].children == [2]
    after = adjusted.get_world_transforms(0)
    for node_index in before:
        assert_matrices_close(before[node_index], after[node_index])


def shared_scene():
    return GLTF2(
        scene=0,
        scenes=[Scene(name="target", nodes=[0]), Scene(name="other", nodes=[0])],
        nodes=[
            Node(name="shared-root", translation=[10.0, 0.0, 0.0], children=[1]),
            Node(
                name="shared-child",
                translation=[1.0, 2.0, 3.0],
                scale=[2.0, 2.0, 2.0],
                children=[2],
            ),
            Node(name="shared-leaf", translation=[0.0, 1.0, 0.0]),
        ],
    )


def test_shared_nodes_are_cloned_only_for_target_scene():
    gltf = shared_scene()
    original_json = gltf.to_json()
    target_before = gltf.get_world_transforms(0)
    other_before = gltf.get_world_transforms(1)

    adjusted = gltf.reparent_node("shared-child", None, scene_index=0)

    assert gltf.to_json() == original_json
    assert adjusted.scenes[1].nodes == [0]
    assert adjusted.nodes[0].children == [1]
    assert adjusted.nodes[1].matrix is None
    assert adjusted.nodes[1].translation == [1.0, 2.0, 3.0]
    assert adjusted.get_world_transforms(1) == other_before

    for name, matrix in zip(
        ("shared-root", "shared-child", "shared-leaf"),
        (target_before[0], target_before[1], target_before[2]),
    ):
        index = node_by_name(adjusted, name, 0)
        assert_matrices_close(matrix, adjusted.get_world_transform(index, 0))
    # Original indices in the target scene resolve through the clone mapping.
    assert_matrices_close(
        target_before[1], adjusted.get_world_transform(1, scene_index=0)
    )
    assert_matrices_close(
        other_before[1], adjusted.get_world_transform(1, scene_index=1)
    )
    assert len(adjusted.nodes) > len(gltf.nodes)


def test_shared_destination_parent_is_cloned_for_target_scene():
    gltf = GLTF2(
        scene=0,
        scenes=[
            Scene(name="target", nodes=[0, 2]),
            Scene(name="other", nodes=[2]),
        ],
        nodes=[
            Node(name="old-parent", children=[1]),
            Node(name="moving", translation=[5.0, 1.0, 0.0]),
            Node(name="shared-new-parent", translation=[2.0, 0.0, 0.0]),
        ],
    )
    target_before = gltf.get_world_transforms(0)
    other_before = gltf.get_world_transforms(1)

    adjusted = gltf.reparent_node("moving", "shared-new-parent", scene_index=0)

    other_parent = node_by_name(adjusted, "shared-new-parent", 1)
    assert other_parent == 2
    assert adjusted.nodes[other_parent].children == []
    assert adjusted.get_world_transforms(1) == other_before

    for name, matrix in zip(
        ("old-parent", "moving", "shared-new-parent"),
        (target_before[0], target_before[1], target_before[2]),
    ):
        index = node_by_name(adjusted, name, 0)
        assert_matrices_close(matrix, adjusted.get_world_transform(index, 0))


def test_rejects_cycle_and_leaves_original_unchanged():
    gltf = nested_scene()
    original_json = gltf.to_json()

    with pytest.raises(GLTFHierarchyError, match="cycle"):
        gltf.reparent_node("root", "leaf")

    assert gltf.to_json() == original_json


def test_rejects_singular_destination_world_transform():
    gltf = GLTF2(
        scene=0,
        scenes=[Scene(nodes=[0, 1])],
        nodes=[
            Node(name="zero-scale-parent", scale=[0.0, 1.0, 1.0]),
            Node(name="moving", translation=[1.0, 2.0, 3.0]),
        ],
    )

    with pytest.raises(GLTFTransformError, match="singular"):
        gltf.reparent_node("moving", "zero-scale-parent")


def test_rejects_parent_outside_scene():
    gltf = GLTF2(
        scene=0,
        scenes=[Scene(nodes=[0])],
        nodes=[Node(name="root"), Node(name="orphan")],
    )

    with pytest.raises(GLTFHierarchyError, match="not part of scene"):
        gltf.reparent_node("root", "orphan")


def test_rejects_animation_and_skinning_assets():
    animated = nested_scene()
    animated.animations.append(object())
    with pytest.raises(GLTFHierarchyError, match="animated or skinned"):
        animated.reparent_node("leaf", "root")

    skinned = nested_scene()
    skinned.nodes[2].skin = 0
    with pytest.raises(GLTFHierarchyError, match="animated or skinned"):
        skinned.reparent_node("leaf", "root")


def test_accepts_existing_matrix_transforms():
    gltf = GLTF2(
        scene=0,
        scenes=[Scene(nodes=[0])],
        nodes=[
            Node(
                name="matrix-parent",
                matrix=[
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    4.0,
                    5.0,
                    6.0,
                    1.0,
                ],
                children=[1],
            ),
            Node(name="moving", translation=[1.0, 2.0, 3.0]),
        ],
    )
    before = gltf.get_world_transform("moving")

    adjusted = gltf.make_scene_root("moving")

    assert adjusted.scenes[0].nodes == [0, 1]
    assert_matrices_close(before, adjusted.get_world_transform("moving"))
