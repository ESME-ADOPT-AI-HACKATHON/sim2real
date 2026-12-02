import pathlib
from typing import Optional, Tuple
import xml.etree.ElementTree as ET
import mujoco


def _static_box(
    name: str,
    pos: Tuple[float, float, float],
    size: Tuple[float, float, float],
    rgba: str,
) -> ET.Element:
    return ET.Element(
        "geom",
        {
            "name": name,
            "type": "box",
            "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
            "size": f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "1",
        },
    )


def _static_cylinder(
    name: str,
    pos: Tuple[float, float, float],
    radius: float,
    half_len: float,
    rgba: str,
) -> ET.Element:
    return ET.Element(
        "geom",
        {
            "name": name,
            "type": "cylinder",
            "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
            "size": f"{radius:.4f} {half_len:.4f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "1",
        },
    )


def build_lab_scene(plateau_xml: pathlib.Path, out_xml: pathlib.Path) -> None:
    tree: ET.ElementTree = ET.parse(str(plateau_xml))
    root: ET.Element = tree.getroot()
    root.set("model", "unitree_G1_D_lab")

    worldbody: Optional[ET.Element] = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found in plateau XML")

    worldbody.append(_static_box("op_table_top", (1.28, 0.0, 0.78), (0.36, 0.62, 0.03), "0.82 0.86 0.90 1"))
    worldbody.append(_static_box("op_table_pedestal", (1.28, 0.0, 0.375), (0.14, 0.18, 0.375), "0.45 0.50 0.56 1"))
    worldbody.append(_static_cylinder("op_table_phantom", (1.15, -0.10, 0.87), 0.09, 0.06, "0.85 0.35 0.30 1"))

    worldbody.append(_static_box("med_cart_right", (0.78, -0.92, 0.44), (0.24, 0.22, 0.44), "0.25 0.52 0.78 1"))
    worldbody.append(_static_cylinder("med_stand_left", (0.85, 0.88, 0.62), 0.12, 0.62, "0.28 0.70 0.52 1"))
    worldbody.append(_static_box("wall_front", (2.40, 0.0, 0.75), (0.04, 2.40, 0.75), "0.72 0.76 0.80 0.55"))
    worldbody.append(_static_box("wall_back", (-1.80, 0.0, 0.75), (0.04, 2.40, 0.75), "0.72 0.76 0.80 0.55"))
    worldbody.append(_static_box("wall_left", (0.30, 2.20, 0.75), (2.10, 0.04, 0.75), "0.68 0.72 0.76 0.55"))
    worldbody.append(_static_box("wall_right", (0.30, -2.20, 0.75), (2.10, 0.04, 0.75), "0.68 0.72 0.76 0.55"))

    ET.indent(tree, space="  ")
    tree.write(str(out_xml), encoding="unicode")

    verify_model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(out_xml))
    print(f"LAB_SCENE_OK path={out_xml} nbody={verify_model.nbody} ngeom={verify_model.ngeom} ncam={verify_model.ncam}")


def main() -> int:
    base_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    build_lab_scene(base_dir / "unitree_G1_D_plateau.xml", base_dir / "unitree_G1_D_lab.xml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
