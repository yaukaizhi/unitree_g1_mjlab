# Human mesh attribution

`standing.obj` is converted (DAE → OBJ, recentered, rotated to +x-forward,
textures stripped) from the `person_standing` model in the OSRF
[gazebo_models](https://github.com/osrf/gazebo_models) repository.

- **Original work**: "Standing person" by Marina Kollmitz
  (kollmitz@cs.uni-freiburg.de), generated with
  [MakeHuman](http://www.makehuman.org/).
- **Original file**:
  https://raw.githubusercontent.com/osrf/gazebo_models/master/person_standing/meshes/standing.dae
- **License**: Creative Commons Attribution 3.0 Unported (CC-BY 3.0) —
  see the upstream
  [LICENSE](https://raw.githubusercontent.com/osrf/gazebo_models/master/LICENSE).
- **Modifications applied here**:
  - DAE → OBJ via `trimesh.load(...).export(...)`.
  - Recentered: feet at z=0, body centered on x=y=0.
  - Rotated -90° around z so the face points along the body's local +x axis.
  - Embedded textures (jeans/tshirt PNGs) dropped; rendered with a uniform
    skin-tone material in MuJoCo.

If you redistribute this asset (or this repo) keep this attribution intact.
