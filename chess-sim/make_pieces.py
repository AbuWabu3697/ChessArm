"""Regenerate the supplied millimetre STL visuals with manifold3d==4.0.0 and trimesh.
Only the generator needs these dependencies. Keep dimensions in sync with scene.PIECES.
"""
from pathlib import Path
from manifold3d import CrossSection, Manifold as M
import trimesh

OUT = Path(__file__).with_name("pieces")


def turn(profile):
    return CrossSection([[(0,profile[0][1]), *profile, (0,profile[-1][1])]]).revolve(48)


def box(size, pos):
    return M.cube(size, center=True).translate(pos)


def ball(r, pos):
    return M.sphere(r, 32).translate(pos)


def carving(profile, thickness):
    # Extrude the horse's silhouette along the lateral axis.
    return CrossSection([profile]).extrude(thickness).rotate((90,0,0)).translate((0,thickness/2,0))


def stem(radius, neck, top):
    return turn([(radius-.6,0),(radius,.65),(radius,2.2),(radius-.65,2.8),
                 (radius-.65,3.3),(radius,3.7),(radius,4.3),(radius-.6,5.2),
                 (radius-1.6,6.2),(radius-1.6,7),(radius-1,7.45),(radius-1,8),
                 (radius-1.65,9),(neck+.3,11),(neck-.35,13),
                 (neck-.85,top*.65),(neck-.6,top*.78),(neck,top-3.4),
                 (neck+.6,top-3),(neck+.6,top-2.6),(neck,top-2.2),
                 (neck+1.2,top-1.3),(neck+1.2,top-.5),(neck+.4,top)])


def knight():
    head = carving([(-5,21),(4,21),(2,26),(-.4,30),(1,31),(5.9,28.9),
                    (8.4,30),(8.6,32.6),(4,37.6),(1,39),(-3,38.8),
                    (-5.5,36),(-6.8,31),(-6.5,26)], 6)
    for side in [-1,1]:
        head += carving([(-3.4,38),(.2,38),(-3.5,42)],1.55).translate((0,side*1.95,0))
        head -= ball(1.05,(2.2,side*3,35.9))
        head -= ball(.64,(7.2,side*3,31.7))
    for z in (27,30,33,36):
        head -= box((3,8,.85),(-7.2,0,z))
    return stem(8.5,5,22) + head


def shapes():
    yield 'pawn', stem(7.5,4.5,23) + ball(5.8,(0,0,28.2))
    tower = turn([(5.1,27),(7.5,29),(7.5,30),(6.8,30.6),(7.5,31.2),(7.5,38)])
    tower -= M.cylinder(6,4.65,4.65,48).translate((0,0,32.8))
    for angle in (0,60,120):
        tower -= box((18,3.1,5.5),(0,0,37)).rotate((0,0,angle))
    yield 'rook', stem(8.5,5,28) + tower
    yield 'knight', knight()
    mitre = turn([(4,31),(5.7,33),(6,35),(5.6,37.5),(4.2,40.2),(1.6,43.8)])
    mitre += ball(2,(0,0,45))
    mitre -= M.cube((1.6,16,13),center=True).rotate((0,34,0)).translate((.1,0,40))
    yield 'bishop', stem(8.5,5,32) + mitre
    crown = turn([(5,40),(6.5,42),(7.6,46),(7.9,48),(8.5,53)])
    crown -= M.cylinder(8,4.2,6.6,48).translate((0,0,46.5))
    for i in range(8):
        a = i*45
        crown -= M.cylinder(7,2.7,2.7,24).rotate((0,90,0)).translate((4,0,52.5)).rotate((0,0,a))
    crown += turn([(3,44),(3,51),(1.9,53)]) + ball(2.6,(0,0,54.4))
    yield 'queen', stem(9.5,5.5,41) + crown
    dome = turn([(5,42),(7,45),(8.3,49),(8.3,50),(7.5,50.8),(7.5,52),(6,53.6),(3,54.4)])
    cross = box((3,3,11),(0,0,58.5))
    for angle in (0,90):
        cross += box((11,3,3),(0,0,59.2)).rotate((0,0,angle))
    yield 'king', stem(10,5.5,43) + dome
    yield 'finial', cross


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, solid in shapes():
        raw = solid.to_mesh()
        mesh = trimesh.Trimesh(raw.vert_properties[:,:3], raw.tri_verts)
        assert mesh.is_volume and mesh.body_count == 1, name
        mesh.export(OUT / (name + '.stl'))
        print(name, mesh.extents, len(mesh.faces))
