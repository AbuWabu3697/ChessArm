"""Offscreen preview of the supplied SO-101 scene without a window server.

MuJoCo still computes all motion. Embree traces the visible triangles, with
simplified materials and lighting. This preview is not for training data.
"""
import numpy as np
import mujoco
import trimesh
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh


class Preview:
    def __init__(self, model, height=480, width=640):
        self.model = model
        self.parts = []
        self.height, self.width = height, width
        geom = mujoco.mjtGeom
        for i, kind in enumerate(model.geom_type):
            if model.geom_group[i] > 2:
                continue
            size = model.geom_size[i]
            material = model.geom_matid[i]
            color = model.mat_rgba[material,:3] if material >= 0 else model.geom_rgba[i,:3]
            if kind == geom.mjGEOM_MESH:
                mesh = model.mesh(model.geom_dataid[i])
                a = mesh.id
                va, fa = model.mesh_vertadr[a], model.mesh_faceadr[a]
                v = model.mesh_vert[va:va+model.mesh_vertnum[a]]
                f = model.mesh_face[fa:fa+model.mesh_facenum[a]]
            else:
                if kind == geom.mjGEOM_BOX:
                    shape = trimesh.creation.box(2 * size)
                elif kind == geom.mjGEOM_CYLINDER:
                    shape = trimesh.creation.cylinder(size[0], 2*size[1], sections=32)
                elif kind == geom.mjGEOM_PLANE:
                    shape = trimesh.creation.box([12,12,.01])
                    shape.apply_translation([0,0,-.005])
                    color = [.19,.255,.32]
                else:
                    raise ValueError(f"Unsupported visible geom {kind}")
                v, f = shape.vertices, shape.faces
            self.parts.append((i, np.array(v, 'f'), np.array(f, 'i'), color))
        self.colors = np.array([p[-1] for p in self.parts] + [[.19,.255,.32]], 'f')
        y,x = np.mgrid[:height,:width]
        self.rays = np.stack((x+.5-width/2,height/2-y-.5,-np.ones_like(x)),axis=-1).reshape(-1,3).astype('f')

    def update_scene(self, data, camera):
        self.data, self.camera = data, self.model.camera(camera).id

    def render(self, *, light_direction=None, grain=0, return_ids=False):
        d, c = self.data, self.camera
        scene = rtcore_scene.EmbreeScene()
        meshes = []
        for i, v, f, _ in self.parts:
            rot = d.geom_xmat[i].reshape(3,3).astype('f')
            xyz = v @ rot.T + d.geom_xpos[i].astype('f')
            meshes.append(TriangleMesh(scene, xyz, f))
        rays = self.rays.copy()
        rays[:,2] *= self.height / (2*np.tan(np.radians(self.model.cam_fovy[c])/2))
        rays = rays @ d.cam_xmat[c].reshape(3,3).astype('f').T
        rays /= np.linalg.norm(rays,axis=1)[:,None]
        origins = np.empty_like(rays)
        origins[:] = d.cam_xpos[c]
        hits = scene.run(origins, rays, output=1)
        ids = hits['geomID']
        valid = ids >= 0
        normals = hits['Ng']
        normals[~valid] = 0
        normals /= np.maximum(1e-12,np.linalg.norm(normals,axis=1))[:,None]
        light = np.array([.32,-.43,.845] if light_direction is None else light_direction, "f")
        shade = .47 + .49*np.maximum(0,normals@light) + .22*np.abs((normals*rays).sum(1))
        points = origins[valid]+hits['tfar'][valid,None]*rays[valid]+normals[valid]*.00005
        shadow = scene.run(points, np.broadcast_to(light,points.shape).copy()) >= 0
        shade[valid] *= np.where(shadow,.72,1.)
        rgb = self.colors[ids]*shade[:,None]
        if grain:
            # Texture is anchored in world space, independent of the camera.
            x,y = points[:,:2].T
            wave = np.sin(1080*x + 3*np.sin(60*y) + np.sin(170*x))
            rgb[valid] *= (1 + grain*wave[:,None])
        image = np.clip(rgb.reshape(self.height,self.width,3)*255,0,255).astype("uint8")
        if return_ids:
            geoms = np.array([p[0] for p in self.parts] + [-1])
            return image, geoms[ids].reshape(self.height,self.width)
        return image

    def close(self):
        pass
