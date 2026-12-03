from dataclasses import dataclass
import json
import pathlib
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


@dataclass(frozen=True)
class InstrumentSpec:
    case_id: str
    name: str
    site_name: str
    arm_side: str
    centre_plateau_xy: Tuple[float, float]
    size_xy: Tuple[float, float]
    diameter_m: float
    height_m: float
    rgba: Tuple[float, float, float, float]


INSTRUMENT_COLORS: Dict[str, Tuple[float, float, float, float]] = {
    "1": (0.10, 0.78, 0.90, 1.0),
    "2": (0.94, 0.94, 0.96, 1.0),
    "3": (0.18, 0.45, 0.92, 1.0),
    "4": (0.88, 0.22, 0.20, 1.0),
    "5": (0.18, 0.78, 0.42, 1.0),
    "6": (0.96, 0.52, 0.10, 1.0),
    "7": (0.94, 0.82, 0.12, 1.0),
    "8": (0.68, 0.28, 0.85, 1.0),
    "9": (0.90, 0.24, 0.62, 1.0),
}


def load_plateau_config(json_path: pathlib.Path) -> Tuple[Tuple[float, float, float], List[InstrumentSpec]]:
    raw: Dict[str, object] = json.loads(json_path.read_text(encoding="utf-8"))
    offset_raw = raw["plateau_dans_torse"]
    offset: Tuple[float, float, float] = (float(offset_raw[0]), float(offset_raw[1]), float(offset_raw[2]))
    specs: List[InstrumentSpec] = []
    cases_dict = raw["cases"]
    for cid in sorted(cases_dict.keys(), key=lambda x: int(x)):
        item = cases_dict[cid]
        cxy = item["centre_plateau"]
        sz = item["taille"]
        cyl = item["cylindre"]
        specs.append(
            InstrumentSpec(
                case_id=str(cid),
                name=str(item["nom"]),
                site_name=str(item["site"]),
                arm_side=str(item["bras"]),
                centre_plateau_xy=(float(cxy[0]), float(cxy[1])),
                size_xy=(float(sz[0]), float(sz[1])),
                diameter_m=float(cyl[0]),
                height_m=float(cyl[1]),
                rgba=INSTRUMENT_COLORS.get(str(cid), (0.8, 0.8, 0.8, 1.0)),
            )
        )
    return offset, specs


def _wall_box(
    name: str,
    center_xy: Tuple[float, float],
    half_x: float,
    half_y: float,
    half_z: float,
    z_center: float,
    rgba: str,
    mass: float = 0.02,
) -> ET.Element:
    return ET.Element(
        "geom",
        {
            "name": name,
            "type": "box",
            "pos": f"{center_xy[0]:.5f} {center_xy[1]:.5f} {z_center:.5f}",
            "size": f"{half_x:.5f} {half_y:.5f} {half_z:.5f}",
            "rgba": rgba,
            "mass": f"{mass:.4f}",
            "friction": "0.8 0.005 0.0001",
        },
    )


def build_tray_body(offset: Tuple[float, float, float], specs: List[InstrumentSpec]) -> ET.Element:
    min_x: float = min(s.centre_plateau_xy[0] - s.size_xy[0] * 0.5 for s in specs)
    max_x: float = max(s.centre_plateau_xy[0] + s.size_xy[0] * 0.5 for s in specs)
    min_y: float = min(s.centre_plateau_xy[1] - s.size_xy[1] * 0.5 for s in specs)
    max_y: float = max(s.centre_plateau_xy[1] + s.size_xy[1] * 0.5 for s in specs)
    cx: float = 0.5 * (min_x + max_x)
    cy: float = 0.5 * (min_y + max_y)
    hx: float = 0.5 * (max_x - min_x)
    hy: float = 0.5 * (max_y - min_y)

    plateau = ET.Element(
        "body",
        {"name": "plateau", "pos": f"{offset[0]:.5f} {offset[1]:.5f} {offset[2]:.5f}"},
    )
    plateau.append(
        _wall_box(
            "plat_floor",
            (cx, cy),
            hx + 0.006,
            hy + 0.006,
            0.004,
            -0.004,
            "0.22 0.25 0.30 1",
            mass=0.35,
        )
    )
    wall_h: float = 0.011
    wall_t: float = 0.002
    rim_t: float = 0.003
    plateau.append(_wall_box("plat_rim_front", (max_x + rim_t, cy), rim_t, hy + 0.006, wall_h, wall_h, "0.45 0.48 0.52 1"))
    plateau.append(_wall_box("plat_rim_back", (min_x - rim_t, cy), rim_t, hy + 0.006, wall_h, wall_h, "0.45 0.48 0.52 1"))
    plateau.append(_wall_box("plat_rim_left", (cx, max_y + rim_t), hx + 0.006, rim_t, wall_h, wall_h, "0.45 0.48 0.52 1"))
    plateau.append(_wall_box("plat_rim_right", (cx, min_y - rim_t), hx + 0.006, rim_t, wall_h, wall_h, "0.45 0.48 0.52 1"))

    for spec in specs:
        px, py = spec.centre_plateau_xy
        sx, sy = spec.size_xy
        plateau.append(
            ET.Element(
                "site",
                {
                    "name": spec.site_name,
                    "pos": f"{px:.5f} {py:.5f} 0.004",
                    "size": "0.008",
                    "rgba": " ".join(f"{c:.3f}" for c in spec.rgba),
                },
            )
        )
        for edge_idx, (ex, ey, ehx, ehy) in enumerate(
            (
                (px + sx * 0.5, py, 0.001, max(0.004, sy * 0.5)),
                (px - sx * 0.5, py, 0.001, max(0.004, sy * 0.5)),
                (px, py + sy * 0.5, max(0.004, sx * 0.5), 0.001),
                (px, py - sy * 0.5, max(0.004, sx * 0.5), 0.001),
            )
        ):
            plateau.append(
                ET.Element(
                    "geom",
                    {
                        "name": f"cell_{spec.case_id}_mark_{edge_idx}",
                        "type": "box",
                        "pos": f"{ex:.5f} {ey:.5f} 0.0005",
                        "size": f"{ehx:.5f} {ehy:.5f} 0.0005",
                        "rgba": "0.52 0.56 0.62 1",
                        "contype": "0",
                        "conaffinity": "0",
                        "density": "0",
                    },
                )
            )
    return plateau


def _strap_prism_vertices(
    pt_a: np.ndarray,
    pt_b: np.ndarray,
    pt_c: np.ndarray,
    thickness: float = 0.004,
) -> List[np.ndarray]:
    normal: np.ndarray = np.cross(pt_b - pt_a, pt_c - pt_a)
    normal = (normal / max(float(np.linalg.norm(normal)), 1e-9)) * (0.5 * thickness)
    return [p + normal for p in (pt_a, pt_b, pt_c)] + [p - normal for p in (pt_a, pt_b, pt_c)]


def add_harness_straps(
    root: ET.Element,
    torso_body: ET.Element,
    contact_el: ET.Element,
    offset: Tuple[float, float, float],
    specs: List[InstrumentSpec],
) -> None:
    asset_el: Optional[ET.Element] = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")

    min_x: float = min(s.centre_plateau_xy[0] - s.size_xy[0] * 0.5 for s in specs)
    max_x: float = max(s.centre_plateau_xy[0] + s.size_xy[0] * 0.5 for s in specs)
    min_y: float = min(s.centre_plateau_xy[1] - s.size_xy[1] * 0.5 for s in specs)
    max_y: float = max(s.centre_plateau_xy[1] + s.size_xy[1] * 0.5 for s in specs)

    x_front: float = offset[0] + 0.030
    x_back: float = offset[0] + min_x - 0.006
    z_top: float = offset[2] + 0.022

    for label, arm_side, sign_y, y_edge in (
        ("gauche", "left", 1.0, offset[1] + max_y + 0.006),
        ("droite", "right", -1.0, offset[1] + min_y - 0.006),
    ):
        pt_a: np.ndarray = np.array([0.03, sign_y * 0.07, 0.30], dtype=float)
        pt_b: np.ndarray = np.array([x_front, y_edge, z_top], dtype=float)
        pt_c: np.ndarray = np.array([x_back, y_edge, z_top], dtype=float)
        verts: List[np.ndarray] = _strap_prism_vertices(pt_a, pt_b, pt_c, thickness=0.004)
        v_str: str = " ".join(f"{float(coord):.5f}" for v in verts for coord in v)
        mesh_name: str = f"sangle_{label}"
        asset_el.append(ET.Element("mesh", {"name": mesh_name, "vertex": v_str}))

        strap_body: ET.Element = ET.Element("body", {"name": mesh_name})
        strap_body.append(
            ET.Element(
                "geom",
                {
                    "name": mesh_name,
                    "type": "mesh",
                    "mesh": mesh_name,
                    "rgba": "1 0.45 0 0.35",
                    "contype": "1",
                    "conaffinity": "1",
                    "group": "0",
                    "density": "0",
                },
            )
        )
        torso_body.append(strap_body)
        for j_link in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link"):
            contact_el.append(ET.Element("exclude", {"body1": mesh_name, "body2": f"{arm_side}_{j_link}"}))


def build_plateau9_scene(
    base_xml_path: pathlib.Path,
    json_path: pathlib.Path,
    out_xml_path: pathlib.Path,
) -> None:
    offset, specs = load_plateau_config(json_path)
    tree: ET.ElementTree = ET.parse(str(base_xml_path))
    root: ET.Element = tree.getroot()
    root.set("model", "unitree_G1_D_plateau")

    torso_body: Optional[ET.Element] = None
    for body in root.iter("body"):
        if body.get("name") == "torso_link":
            torso_body = body
            break
    if torso_body is None:
        raise RuntimeError("torso_link not found in base MJCF")

    tray_body: ET.Element = build_tray_body(offset, specs)
    torso_body.append(tray_body)

    contact_el: Optional[ET.Element] = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    contact_el.append(ET.Element("exclude", {"body1": "torso_link", "body2": "plateau"}))
    contact_el.append(ET.Element("exclude", {"body1": "Yaw_Link", "body2": "plateau"}))
    add_harness_straps(root, torso_body, contact_el, offset, specs)

    worldbody: Optional[ET.Element] = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found in base MJCF")

    key_el: Optional[ET.Element] = root.find("./keyframe/key")
    if key_el is None:
        raise RuntimeError("home keyframe not found in base MJCF")

    qpos_vals: List[float] = [float(v) for v in key_el.get("qpos", "").split()]
    ctrl_vals: List[float] = [float(v) for v in key_el.get("ctrl", "").split()]

    arm_ready_left: List[float] = [-0.35, 0.42, 0.0, -0.75, 0.0, 0.08, 0.0]
    arm_ready_right: List[float] = [-0.35, -0.42, 0.0, -0.75, 0.0, 0.08, 0.0]
    qpos_vals[19] = 0.0
    qpos_vals[21:28] = arm_ready_left
    qpos_vals[30:37] = arm_ready_right
    ctrl_vals[4] = 0.0
    ctrl_vals[6:13] = arm_ready_left
    ctrl_vals[13:20] = arm_ready_right
    key_el.set("qpos", " ".join(f"{v:.5g}" for v in qpos_vals))
    key_el.set("ctrl", " ".join(f"{v:.5g}" for v in ctrl_vals))

    compiler_el: Optional[ET.Element] = root.find("compiler")
    orig_meshdir: str = compiler_el.get("meshdir", "meshes") if compiler_el is not None else "meshes"
    if compiler_el is not None:
        compiler_el.set("meshdir", str((base_xml_path.parent / orig_meshdir).resolve()))

    base_model: mujoco.MjModel = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if compiler_el is not None:
        compiler_el.set("meshdir", orig_meshdir)
    base_data: mujoco.MjData = mujoco.MjData(base_model)
    mujoco.mj_resetDataKeyframe(base_model, base_data, 0)
    mujoco.mj_forward(base_model, base_data)
    plat_id: int = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "plateau")
    plat_pos: np.ndarray = base_data.xpos[plat_id].copy()

    obj_qpos_ext: List[float] = []
    for spec in specs:
        ox: float = float(plat_pos[0]) + spec.centre_plateau_xy[0]
        oy: float = float(plat_pos[1]) + spec.centre_plateau_xy[1]
        oz: float = float(plat_pos[2]) + spec.height_m * 0.5 + 0.001
        inst_body = ET.Element(
            "body",
            {"name": f"inst_{spec.case_id}_{spec.name}", "pos": f"{ox:.5f} {oy:.5f} {oz:.5f}"},
        )
        inst_body.append(ET.Element("freejoint", {"name": f"inst_{spec.case_id}_free"}))
        inst_body.append(
            ET.Element(
                "geom",
                {
                    "name": f"geom_inst_{spec.case_id}_{spec.name}",
                    "type": "cylinder",
                    "size": f"{spec.diameter_m * 0.5:.5f} {spec.height_m * 0.5:.5f}",
                    "rgba": " ".join(f"{c:.3f}" for c in spec.rgba),
                    "mass": "0.08",
                    "friction": "1.2 0.01 0.005",
                    "condim": "4",
                },
            )
        )
        worldbody.append(inst_body)
        obj_qpos_ext.extend([ox, oy, oz, 1.0, 0.0, 0.0, 0.0])

    full_qpos: List[float] = qpos_vals + obj_qpos_ext
    key_el.set("qpos", " ".join(f"{v:.5g}" for v in full_qpos))

    ET.indent(tree, space="  ")
    tree.write(str(out_xml_path), encoding="unicode")

    verify_model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(out_xml_path))
    verify_data: mujoco.MjData = mujoco.MjData(verify_model)
    mujoco.mj_resetDataKeyframe(verify_model, verify_data, 0)
    for _ in range(500):
        mujoco.mj_step(verify_model, verify_data)
    verify_plat_id: int = mujoco.mj_name2id(verify_model, mujoco.mjtObj.mjOBJ_BODY, "plateau")
    non_tray_hits: int = 0
    torso_id: int = mujoco.mj_name2id(verify_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    for idx in range(verify_data.ncon):
        con = verify_data.contact[idx]
        b1: int = int(verify_model.geom_bodyid[con.geom1])
        b2: int = int(verify_model.geom_bodyid[con.geom2])
        if (b1 == torso_id and b2 == verify_plat_id) or (b2 == torso_id and b1 == verify_plat_id):
            non_tray_hits += 1
    print(
        f"PLATEAU9_SCENE_OK path={out_xml_path} nq={verify_model.nq} ncam={verify_model.ncam} "
        f"plat_world={np.round(verify_data.xpos[verify_plat_id], 3).tolist()} torso_plat_hits={non_tray_hits}"
    )


def main() -> int:
    base_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
    base_xml: pathlib.Path = base_dir / "unitree_G1_D.xml"
    json_path: pathlib.Path = base_dir.parent / "config" / "cases_plateau9.json"
    out_xml: pathlib.Path = base_dir / "unitree_G1_D_plateau.xml"
    build_plateau9_scene(base_xml, json_path, out_xml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
