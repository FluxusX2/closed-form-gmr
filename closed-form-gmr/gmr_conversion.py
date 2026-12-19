"""Mesh-to-Gaussian conversions for the Gaussian Mesh Renderer (GMR).

* ``gmr_original``   : verbatim port of GMR's ``mesh_facets_to_3d_covars``
                       (local frame + 2D moments + eigendecomposition + area rule),
                       with an optional extra scale so that any kappa can be used.
* ``closed_form``    : Sigma = kappa * Sigma_star + s_z^2 n n^T with
                       Sigma_star = 1/12 * sum_h (v_h - m)(v_h - m)^T
                       (forward-KL optimal planar Gaussian, Darijani et al. 2026).
                       The factor D = [v_h - m]_h is linear in the vertices, so no
                       eigendecomposition and no local frame are needed.

Both return (means [F,3], covars [F,3,3], colors [F,3], valid [F]).
"""
import math

import torch

KAPPA_GMR = 6.0 * math.sqrt(3.0) / math.pi  # = |sigma| / (pi sqrt(l1 l2)), constant for every triangle
KAPPA_KL = 1.0                              # moment matching (forward-KL optimal)


def _K(p, q):
    return math.factorial(p) * math.factorial(q) / math.factorial(p + q + 2)


def _tri_stats_2d(verts, eps=1e-14):
    """Port of GMR compute_triangles_statistics_batched (verts [N,3,2])."""
    A, B, C = verts[:, 0], verts[:, 1], verts[:, 2]
    AB, AC = B - A, C - A
    cross_val = AB[:, 0] * AC[:, 1] - AB[:, 1] * AC[:, 0]
    area = 0.5 * torch.abs(cross_val)
    centroid = (A + B + C) / 3.0
    xA, yA = A[:, 0], A[:, 1]
    L, N_, M, O = AB[:, 0], AB[:, 1], AC[:, 0], AC[:, 1]
    i00, i10, i01 = 2 * area * _K(0, 0), 2 * area * _K(1, 0), 2 * area * _K(0, 1)
    i20, i11, i02 = 2 * area * _K(2, 0), 2 * area * _K(1, 1), 2 * area * _K(0, 2)
    a = torch.clamp_min(area, eps)
    Ex2 = ((xA ** 2) * i00 + (L ** 2) * i20 + (M ** 2) * i02 + 2 * xA * L * i10 + 2 * xA * M * i01 + 2 * L * M * i11) / a
    Ey2 = ((yA ** 2) * i00 + (N_ ** 2) * i20 + (O ** 2) * i02 + 2 * yA * N_ * i10 + 2 * yA * O * i01 + 2 * N_ * O * i11) / a
    Exy = ((xA * yA) * i00 + (xA * N_ + yA * L) * i10 + (xA * O + yA * M) * i01
           + (L * N_) * i20 + (M * O) * i02 + (L * O + M * N_) * i11) / a
    mx, my = centroid[:, 0], centroid[:, 1]
    cov = torch.zeros(verts.shape[0], 2, 2, dtype=verts.dtype, device=verts.device)
    cov[:, 0, 0] = Ex2 - mx * mx
    cov[:, 1, 1] = Ey2 - my * my
    cov[:, 0, 1] = Exy - mx * my
    cov[:, 1, 0] = Exy - mx * my
    valid = area > eps
    area_out, centroid_out, cov_out = area.clone(), centroid.clone(), cov.clone()
    area_out[~valid] = 0.0
    centroid_out[~valid] = 0.0
    cov_out[~valid] = 0.0
    return area_out, centroid_out, cov_out


def face_normals(verts, faces, eps=1e-14):
    v = verts[faces]
    n = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1)
    return n / (n.norm(dim=-1, keepdim=True) + eps)


def gmr_original(verts, faces, vert_colors=None, kappa=None, short_z=1e-3, eps=1e-14, normals=None):
    """Faithful port of GMR main.py::mesh_facets_to_3d_covars.

    kappa=None reproduces GMR exactly (area rule). A numeric kappa rescales the
    result by kappa / KAPPA_GMR (the area rule always yields KAPPA_GMR).
    """
    dtype, device = verts.dtype, verts.device
    face_verts = verts[faces]
    fn = face_normals(verts, faces) if normals is None else normals.to(verts.dtype)  # main.py: .to(dtype)
    fn = fn / (fn.norm(dim=-1, keepdim=True) + eps)
    A, B, C = face_verts[:, 0], face_verts[:, 1], face_verts[:, 2]
    AB, AC = B - A, C - A
    area_3d = 0.5 * torch.norm(torch.cross(AB, AC, dim=1), dim=1)
    valid = area_3d > eps
    u = AB / (torch.norm(AB, dim=1, keepdim=True) + eps)
    ct = torch.cross(fn, u, dim=1)
    v = ct / (torch.norm(ct, dim=1, keepdim=True) + eps)
    B2 = torch.stack([(AB * u).sum(-1), (AB * v).sum(-1)], -1)
    C2 = torch.stack([(AC * u).sum(-1), (AC * v).sum(-1)], -1)
    A2 = torch.zeros_like(B2)
    area_2d, centroid_2d, cov_2d = _tri_stats_2d(torch.stack([A2, B2, C2], 1), eps=eps)
    means = A + centroid_2d[:, :1] * u + centroid_2d[:, 1:] * v
    evals, evecs = torch.linalg.eigh(cov_2d)
    evals, evecs = evals.flip(dims=(1,)), evecs.flip(dims=(2,))
    lam1, lam2 = evals[:, 0].clamp_min(eps), evals[:, 1].clamp_min(eps)
    ellipse_area = math.pi * torch.sqrt(lam1 * lam2).clamp_min(eps)
    alpha = area_2d.clamp_min(1e-14) / ellipse_area
    if kappa is not None:
        alpha = alpha * (kappa / KAPPA_GMR)
    lam1, lam2 = lam1 * alpha, lam2 * alpha
    v1, v2 = evecs[:, :, 0], evecs[:, :, 1]
    x3 = v1[:, 0:1] * u + v1[:, 1:2] * v
    y3 = v2[:, 0:1] * u + v2[:, 1:2] * v
    x3 = x3 / (x3.norm(dim=1, keepdim=True) + eps)
    y3 = y3 / (y3.norm(dim=1, keepdim=True) + eps)
    F_ = face_verts.shape[0]
    R = torch.stack([x3, y3, fn], dim=2)
    lam = torch.zeros(F_, 3, 3, dtype=dtype, device=device)
    lam[:, 0, 0], lam[:, 1, 1], lam[:, 2, 2] = lam1, lam2, short_z ** 2
    covars = R.bmm(lam.bmm(R.transpose(1, 2)))
    colors = vert_colors[faces].mean(1) if vert_colors is not None else None
    return means, covars, colors, valid


def closed_form(verts, faces, vert_colors=None, kappa=KAPPA_GMR, short_z=1e-3, eps=1e-14, normals=None):
    """Sigma = kappa/12 * D^T D + s_z^2 n n^T, D = [v_h - m]_h (linear in the vertices)."""
    fv = verts[faces]                       # [F,3,3]
    means = fv.mean(1)                      # [F,3]
    D = fv - means[:, None, :]              # [F,3(h),3]
    covars = (kappa / 12.0) * torch.einsum('fhi,fhj->fij', D, D)
    if short_z > 0:
        n = face_normals(verts, faces, eps) if normals is None else normals
        covars = covars + (short_z ** 2) * n[:, :, None] * n[:, None, :]
    colors = vert_colors[faces].mean(1) if vert_colors is not None else None
    valid = torch.ones(faces.shape[0], dtype=torch.bool, device=verts.device)
    return means, covars, colors, valid


def closed_form_factor(verts, faces, kappa=KAPPA_GMR):
    """Covariance square-root factor L with Sigma_inplane = L L^T (L = sqrt(kappa/12) D^T, 3x3, rank 2).

    Useful for kernels that want a factor instead of the full matrix.
    """
    fv = verts[faces]
    D = fv - fv.mean(1, keepdim=True)
    return math.sqrt(kappa / 12.0) * D.transpose(1, 2)


# ----- KL bookkeeping (closed forms from the exercise / Darijani et al.) -----
C2_MIN_KL = math.log(math.pi * math.e / (3 * math.sqrt(3)))  # ~0.4970 nats


def excess_kl(kappa):
    """D_KL(U_sigma || N(m*, kappa Sigma*)) - min, for a planar Gaussian (k=2)."""
    return math.log(kappa) + 1.0 / kappa - 1.0
