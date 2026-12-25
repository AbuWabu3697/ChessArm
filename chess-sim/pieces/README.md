# SO-101 chess pieces

Merge the chess-sim folder into your existing copy of the simulation. Keep scene.py and pieces/ together. The seven STL files are in millimetres. The king uses king.stl and a separate gold cross (finial.stl). Both teams share the meshes and face one another. The board and spare queens use the same geometry.

The models are for visualization. Two hidden weighted cylinders still determine contacts and inertia for each piece. Details like the knight's muzzle and crown tips can visually intersect the jaws. Revalidate contact geometry before using these meshes for physical fitting or grasp training.

No new runtime packages are needed. To edit the designs, change make_pieces.py and run it with manifold3d 4.0.0 and trimesh 5.2.6. To see the new set in motion, run ./sim live --moves "g1f3" from the project root. Older saved MP4s and PNGs are snapshots of the earlier design.
