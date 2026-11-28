---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.5
kernelspec:
  name: python3
  display_name: Python 3 (ipykernel)
  language: python
---

# Coordinate port plan for SK2-API

Written 2026-09-10.

| date | who | change |
| --- | --- | --- |
| 2026-11-28 | claude-code:claude-opus-5-5 | Convert to an executed notebook; add the `hessian-refactor` status of §14, rule 8 of §6, and §16 |
| 2026-11-24 | Matthew Brett | Update for ports; remove the task list |
| 2026-09-12 | Matthew Brett | Adapt the plan to progress and analysis |
| 2026-09-11 | Matthew Brett | Update notebooks |
| 2026-09-10 | Matthew Brett | Create plan |

Related:

* [PR #8329](https://github.com/scikit-image/scikit-image/pull/8329), "DOC:
  note radians where missing, or incorrect": the documentation half of D6
  (§4).
* `skimage-workbooks` `on_warp_maps.md` cites Option A of §11.4.
* `skimage-workbooks` `on_hessian_det_approx.md` and `on_surf_dlib_port.md`:
  the SURF determinant of §16.

This plan moves `src/_skimage2` to the array ("ij") coordinate convention in
stages. Each stage leaves `src/_skimage2`, `src/skimage` and both test trees
testable. The plan is a set of decisions and stages; this notebook runs every
measurement that the decisions depend on, against scikit-image `main` at commit
`c8a5265`, and against two branches where the plan says so.

It is a companion to `coordinate_review.md` (what we want) and
`skimage2_port_background.md` (how the port works). File references are to
`src/_skimage2`, unless the text says otherwise. Coordinates are in array order:
the first index runs down the picture.

The review that this plan follows adds a naming policy that changes the scope
of Group A, settles D4 and the `predict_x` replacement, adds `channel_axis=`
and `plane_axis=` work, adds `_euler_rotation_matrix` to the angle list, and
supplies a survey of 3-D capable functions. Decision D7 records the naming
policy. Read it first.

One error is fixed in the review: its `channel_axis` list put `profile_line`
in `graph/_rag.py`, where it is `measure/profile.py`, and listed `show_rag`
twice.

## The stages in brief

The port runs in seven stages (§7). Each stage is a set of pull requests, and
each pull request holds one group of work (§3): Group A changes names and no
numbers, Group B changes numbers, Group C changes angles.

| stage | what it does | group | depends on | status |
| --- | --- | --- | --- | --- |
| 0 | Write the convention document (D1 to D5); add `_flip_coords`, `_flip_matrix` and `rename_params`; optional name checker | — | — | not started |
| 1 | Tuple signatures in `draw` (D1); `feature`, `measure` and other prose; `CONTRIBUTING.rst` first, then the `(M, N)` to `(I, J)` sweep; `channel_axis=` and `plane_axis=` | A | 0.1 | not started |
| 2 | Remove `order='xy'` from `structure_tensor` and `hessian_matrix`; keep it in the SK1 shim | B | `hessian-refactor`, so that one reversal shim serves both functions (§14) | `hessian-refactor` branch exists, not merged |
| 3 | Isolated flips, any order: `points_in_poly`, the circle and ellipse models, Hough outputs, `rank` shifts, `ellipsoid`, the haar and LBP functions, `line_nd` rounding, `line` endpoint order | B | 0 | not started |
| 4 | The transform cluster: refactor with no behaviour change, then the flip of `warp`, `warp_coords`, `_warp_fast` and the constructors, then the other transforms and in-tree users | B | 0.2 | not started |
| 5 | Angles: sign of rotation (D2), degrees to radians (D6), `regionprops.orientation`, ellipses, Hough, `radon` family, Gabor | C | 4 | wording done in PR #8329 |
| 6 | Close out: name checker on the whole tree, review the migration guide, port `doc/examples` | — | 1 to 5 | not started |

Three points control the risk:

* **Stage 4.2, the flip of `warp`, is the highest-risk pull request.** The
  same call gives a different picture and does not raise (§10). Write the
  mirror tests in Stage 4.1, before the flip, and add the M1 and M2 checks in
  the same pull request as the flip.
* **`rotate` changes twice in one argument**: its sign in Stage 5 (D2) and its
  units (D6). Describe the two changes in one migration entry.
* **Two defects outside the port affect it.** Released `hessian_matrix` gives
  a different mixed element for each `order` at the border (§14.2), which
  `hessian-refactor` fixes. Released `hessian_matrix_det(approximate=True)`
  and `blob_doh` shift their output by one pixel on both axes (§16), which
  `surf-fixes` fixes. Rule 8 of §6 catches that kind of shift, where rule 7
  does not.

## Setup

```{code-cell} ipython3
import ast
import hashlib
import importlib.metadata
import inspect
import itertools
import json
import re
import tarfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pooch
from IPython.display import display
from scipy import ndimage as ndi
```

The subject under test is the installed scikit-image. The first cell checks
that it is the commit the notebook names, because every line number and every
measurement below belongs to that commit.

```{code-cell} ipython3
import skimage as ski
from skimage import data, img_as_float
from skimage.draw import disk, line, line_nd
from skimage.feature import (blob_doh, hessian_matrix, hessian_matrix_det,
                             structure_tensor)
from skimage.measure import label
from skimage.transform import (AffineTransform, ProjectiveTransform,
                               integral_image, rotate, swirl, warp)
import _skimage2.feature.blob as blob_module

SKIMAGE_COMMIT = "c8a5265b27f26d4d1453f55a8bdc780e32ad0dab"
try:
    installed = json.loads(
        importlib.metadata.distribution("scikit-image").read_text("direct_url.json"))
    installed_commit = installed["vcs_info"]["commit_id"]
except (FileNotFoundError, KeyError):
    # Installed from a wheel (as in CI): no vcs_info in direct_url.json, but
    # the commit is the last component of the distribution version, e.g.
    # 0.27.0rc2.dev0+git20261123.c8a5265 (ski.__version__ drops the local
    # +git... segment, so use importlib.metadata here).
    installed_commit = importlib.metadata.version("scikit-image").rsplit(".", 1)[-1]
assert SKIMAGE_COMMIT.startswith(installed_commit), (
    f"installed scikit-image at {installed_commit!r}, "
    f"expected {SKIMAGE_COMMIT!r}")
print("scikit-image", ski.__version__, "at", SKIMAGE_COMMIT[:7])
```

The source tree of that commit, for line numbers and for `doc/examples`, which
the installed package does not contain. `pooch` checks its hash.

```{code-cell} ipython3
SOURCE = tarfile.open(pooch.retrieve(
    "https://codeload.github.com/scikit-image/scikit-image/tar.gz/" + SKIMAGE_COMMIT,
    known_hash="sha256:55a915ead0afe533bb48450c4b89c607c2a7332ddc0ac5cf76ad3273acffb169",
    fname=f"skimage-{SKIMAGE_COMMIT[:7]}.tar.gz"))
SOURCE_ROOT = SOURCE.getnames()[0].split("/")[0]
```

Two branches of scikit-image on `matthew-brett/scikit-image` change code that
this plan concerns. `hessian-refactor` changes `hessian_matrix` (§14), and
`surf-fixes`, which builds on it, changes `hessian_matrix_det` (§16). The two
files are fetched at the last commit of `surf-fixes`, and checked by hash.

```{code-cell} ipython3
# Comparators: the branch files.
BRANCH_COMMIT = "dffbec96b9a93307b313c6fbd432b51aceef2a02"
BRANCH_URL = ("https://raw.githubusercontent.com/matthew-brett/scikit-image/"
              f"{BRANCH_COMMIT}/src/_skimage2/feature/")
BRANCH_CORNER = open(pooch.retrieve(
    BRANCH_URL + "corner.py",
    known_hash="sha256:78903952eb3b86d03f6a55db381d9d2ce4e796438e8f966144b38c95c8c20c45",
    fname="branch-corner.py")).read()
BRANCH_SURF = open(pooch.retrieve(
    BRANCH_URL + "_hessian_det_appx_pythran.py",
    known_hash="sha256:9c151e192f48378494b432cd6ef26c27e14216469466ac05ce151c71147c6b58",
    fname="branch-hessian-det-appx.py")).read()
```

```{code-cell} ipython3
# Comparators: other libraries that draw lines (§13).
import cv2
import PIL
from PIL import Image, ImageDraw

print("OpenCV", cv2.__version__, "| Pillow", PIL.__version__)
```

```{code-cell} ipython3
# Categorical slots 1-2 of the default palette, as in skimage-workbooks.
# validate_palette.js, light mode: all checks pass; contrast WARN for slot 2,
# so every chart labels its panels in text.
COLOURS = {"main": "#257de0", "branch": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#dedcd5"
plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 9, "axes.titlesize": 9,
     "axes.titlecolor": MUTED, "axes.edgecolor": GRID,
     "figure.facecolor": "white"})
```

## Helpers

### Source

```{code-cell} ipython3
def source_lines(path):
    """Lines of `path`, relative to the repository root, at SKIMAGE_COMMIT."""
    member = SOURCE.extractfile(f"{SOURCE_ROOT}/{path}")
    return member.read().decode().splitlines()


def find_line(path, pattern):
    """Line numbers in `src/_skimage2/<path>` that match the regex `pattern`."""
    lines = source_lines(f"src/_skimage2/{path}")
    return [i for i, text in enumerate(lines, 1) if re.search(pattern, text)]


def site_table(sites):
    """Table of `(what, path, pattern)` sites, with the line of each match."""
    rows = []
    for what, path, pattern in sites:
        found = find_line(path, pattern)
        assert found, f"no match for {what!r}"
        rows.append({"what": what,
                     "where": f"{path}:{', '.join(map(str, found))}",
                     "text": source_lines(f"src/_skimage2/{path}")[found[0] - 1].strip()})
    return pd.DataFrame(rows)
```

### Lines

`pixels` turns the row and column arrays of a drawing function into a set of
`(row, col)` pairs, so that two drawings compare with `==`.

```{code-cell} ipython3
def pixels(rr, cc):
    """Set of (row, col) pairs."""
    return set(zip(np.asarray(rr).tolist(), np.asarray(cc).tolist()))


def sk_line(p, q):
    """`draw.line` from p to q."""
    return pixels(*line(*p, *q))


def sk_line_nd(p, q):
    """`draw.line_nd` from p to q, with the stop point."""
    return pixels(*line_nd(p, q, endpoint=True))


def pillow_line(p, q, n=40, offset=10):
    """Pillow `ImageDraw.line`; Pillow takes (x, y), so the pairs are swapped."""
    image = Image.new("1", (n, n), 0)
    ImageDraw.Draw(image).line([(p[1] + offset, p[0] + offset),
                                (q[1] + offset, q[0] + offset)], fill=1)
    rr, cc = np.nonzero(np.array(image))
    return pixels(rr - offset, cc - offset)


def opencv_line(p, q, connectivity, n=40, offset=10):
    """OpenCV `cv2.line` with 4 or 8 connectivity; (x, y) points, swapped."""
    image = np.zeros((n, n), np.uint8)
    cv2.line(image, (p[1] + offset, p[0] + offset), (q[1] + offset, q[0] + offset),
             1, 1, connectivity)
    rr, cc = np.nonzero(image)
    return pixels(rr - offset, cc - offset)


def line_samples(p, q):
    """The samples `line_nd` takes, with the stop point: ceil(max |q - p|) + 1."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.linspace(p, q, int(np.ceil(np.max(np.abs(q - p)))) + 1)


def line_nd_half_up(p, q):
    """`line_nd` with round half up, `floor(x + 1/2)`, instead of half to even."""
    return {tuple(s) for s in np.floor(line_samples(p, q) + 0.5).astype(int).tolist()}


def sk_line_sorted(p, q):
    """`draw.line` with the two endpoints sorted first."""
    p, q = sorted([tuple(p), tuple(q)])
    return sk_line(p, q)


def box_pairs(n):
    """Every ordered pair of integer points in an n x n box."""
    points = list(itertools.product(range(n), repeat=2))
    return [(p, q) for p in points for q in points]


def reversal_rate(draw, pairs):
    """Fraction of pairs that draw the same pixels from either end."""
    return np.mean([draw(p, q) == draw(q, p) for p, q in pairs])


def translation_rate(draw, pairs, shift=3):
    """Fraction of pairs that draw the same shape after a shift of both ends."""
    def moved(p):
        return (p[0] + shift, p[1] + shift)
    return np.mean([draw(p, q) == {(r - shift, c - shift) for r, c in draw(moved(p), moved(q))}
                    for p, q in pairs])
```

### Errors

The error measures name their denominator.

```{code-cell} ipython3
def error_of_max(got, want):
    """Largest absolute difference, as a fraction of the largest |want|."""
    return np.abs(got - want).max() / np.abs(want).max()
```

### The branch Hessian

`_hessian_matrix_with_gaussian` and the kernel it uses need only NumPy and
`scipy.ndimage`, so the two functions run here from the fetched branch file.

```{code-cell} ipython3
def branch_functions(source, names, namespace):
    """Run the functions `names` of `source` in `namespace`; return it."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "branch", "exec"), namespace)
    return namespace


BRANCH = branch_functions(
    BRANCH_CORNER, {"_gaussian_derivative_kernel", "_hessian_matrix_with_gaussian"},
    {"np": np, "ndi": ndi})


def branch_hessian(image, sigma, mode="constant", cval=0):
    """`[Hrr, Hrc, Hcc]` from the branch, Gaussian-derivative path."""
    sigma = (float(sigma),) * image.ndim if np.isscalar(sigma) else tuple(sigma)
    return BRANCH["_hessian_matrix_with_gaussian"](image.astype(float), sigma, mode, cval)
```

### The branch SURF determinant

The branch file is plain Python, in the form that Pythran compiles. It loops
over pixels, so it is slow on whole photographs. `surf_det` computes the same
filters by correlation with the three SURF kernels; §16 checks that the two
agree, and then uses `surf_det` on the larger images.

```{code-cell} ipython3
SURF_PORT = {"__name__": "surf_port"}
exec(compile(BRANCH_SURF, "branch-hessian-det-appx.py", "exec"), SURF_PORT)


def surf_kernels(lobe):
    """`(Dxx, Dyy, Dxy)` SURF kernels for an odd `lobe`, in a 3 * lobe square."""
    size = 3 * lobe
    mid = size // 2
    rows = slice(mid - lobe + 1, mid + lobe)
    middle = slice(mid - lobe // 2, mid + lobe // 2 + 1)
    dxx = np.zeros((size, size))
    dxx[rows, :] = 1
    dxx[rows, middle] = -2
    before, after = slice(mid - lobe, mid), slice(mid + 1, mid + lobe + 1)
    dxy = np.zeros((size, size))
    dxy[before, after] = dxy[after, before] = 1
    dxy[before, before] = dxy[after, after] = -1
    return dxx, dxx.T, dxy


def surf_det(image, sigma):
    """The branch's determinant, by correlation; zero outside the image."""
    lobe = SURF_PORT["_surf_lobe"](sigma)
    dxx, dyy, dxy = (ndi.correlate(image, k, mode="constant") / (3 * lobe) ** 2
                     for k in surf_kernels(lobe))
    return dxx * dyy - 0.81 * dxy**2
```

### Geometric checks

Rule 7 and rule 8 of §6, as functions. Each returns the largest difference as
a fraction of the largest absolute output.

```{code-cell} ipython3
def transpose_error(func, image):
    """Rule 7: func of the transposed image, transposed back, against func."""
    want = func(image)
    return error_of_max(func(image.T).T, want)


def half_turn_error(func, image):
    """Rule 8: func of the image turned by 180 degrees, turned back, against func."""
    want = func(image)
    return error_of_max(func(image[::-1, ::-1])[::-1, ::-1], want)
```

## 1. Goal

In SK2-API, a coordinate of length D always indexes the first D axes of the
image array, in order. No function reverses the order of the first two
coordinates. Axes have names by position — `i, j, k` for indices, `I, J, K` for
lengths, per decision D7 — so no parameter, return value or docstring uses
`x`, `y`, `row`, `column`, `plane`, `M` or `N` to name an image axis. Where a
function must treat one axis differently, a `channel_axis=` or `plane_axis=`
keyword says which, and the docstring says so.

SK1-API (`src/skimage`) keeps its present behaviour, bit for bit.

## 2. What the code does now

The transform classes are already dimension-agnostic. They multiply an
`(N, D)` array of coordinates by a matrix, and they do not know about images.
The reversal happens only where transforms meet an image, and in the named
constructor parameters:

```{code-cell} ipython3
site_table([
    ("warp_coords builds the grid as (col, row)", "transform/_warps.py",
     r"np\.indices\(\(cols, rows\)"),
    ("_warp_fast calls transform_func(tfc, tfr)", "transform/_warps_cy.pyx",
     r"transform_func\(tfc, tfr"),
    ("matrix_transform documents x, y", "transform/_geometric.py", r"x, y coordinates"),
    ("swirl takes center as (column, row)", "transform/_warps.py",
     r"center : .*column, row"),
    ("rotate takes center as (cols, rows)", "transform/_warps.py",
     r"this parameter is \(cols, rows\)"),
    ("warp_polar takes center as (row, col)", "transform/_warps.py",
     r"center : .*row, col"),
])
```

`warp` already uses array order for the N-D path, where `inverse_map` is an
array of coordinates. Only the 2-D callable path reverses. SKIP-4 gives this
inconsistency as its first example. `warp_polar` is already correct.

Three other facts control the cost of the work.

* `doc/examples` uses only SK1-API. A change in SK2-API does not touch the
  gallery until we port the gallery:

```{code-cell} ipython3
EXAMPLES = {name.split("doc/examples/")[1]: SOURCE.extractfile(name).read().decode()
            for name in SOURCE.getnames()
            if name.startswith(f"{SOURCE_ROOT}/doc/examples/") and name.endswith(".py")}


def imported_packages(source):
    """Top-level package of each import statement in `source`."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module.split(".")[0]
        elif isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)


counts = pd.Series([p for s in EXAMPLES.values() for p in imported_packages(s)]).value_counts()
print(f"{len(EXAMPLES)} gallery files; import statements of skimage: "
      f"{counts.get('skimage', 0)}, of skimage2: {counts.get('skimage2', 0)}")
```

* `tests/skimage` and `tests/skimage2` are near-duplicates today. A flip makes
  them diverge. That divergence is the signal a reviewer reads.
* `skimage` shims share their docstrings with `_skimage2` through
  `adapt_doctests`, which rewrites import names only. A shim whose behaviour
  differs from `_skimage2` must own its docstring. `skimage/feature/corner.py`
  (`corner_peaks`) is the model to copy.

## 3. Three groups of work

Sort every affected name into one of three groups. The groups have very
different risk, and one pull request must not mix them.

### Group A — names and signatures, no numbers change

The code is already in array order. Only parameters, return names and prose
are wrong. Decision D7 fixes the target vocabulary: `i, j, k` for indices,
`I, J, K` for lengths.

* `draw`: `r0, c0, r1, c1` -> `i0, j0, i1, j1`; `rr, cc` -> `ii, jj`
  (`draw/draw.py`, `draw/_draw.pyx`, `draw/_polygon2mask.py`,
  `draw/_random_shapes.py`).
* `feature`: keypoints and blobs are already `(row, col)` (`feature/util.py`,
  `feature/orb.py`, `feature/sift.py`, `feature/blob.py`, `feature/brief.py`,
  `feature/censure.py`).
* `measure`: `find_contours`, `regionprops` prose, `profile_line`, `moments`.
* `graph`, `segmentation`, `registration`, `morphology`, `util`: prose only.

**A4. The shape-label sweep.** Per D7, replace `(M, N)` with `(I, J)`, and
`(P, M, N)` or `(L, M, N)` with `(I, J, K)`, across the docstrings. The
review's modules marked "replace throughout", with no other change, are pure
sweep:

`filters/_gabor.py`, `filters/_sparse.py`, `filters/morphsnakes.py`,
`filters/edges.py`, `filters/lpi_filter.py`, `feature/corner.py`,
`feature/_daisy.py`, `feature/haar.py`, `feature/_haar.pyx`,
`feature/texture.py`, `measure/_colocalization.py`, `measure/_find_contours.py`,
`measure/_pnpoly.pyx`, `measure/entropy.py`, `measure/pnpoly.py`,
`morphology/convex_hull.py`, `restoration/deconvolution.py`,
`segmentation/_chan_vese.py`, `segmentation/thresholding.py`,
`segmentation/_quickshift_cy.pyx`, `segmentation/_felzenszalb_cy.pyx`,
`util/compare.py`.

The size of the sweep, counted at this commit:

```{code-cell} ipython3
shape_label = re.compile(r"\((?:[PL], )?M, N")
sweep = {name.split("src/_skimage2/")[1]: len(shape_label.findall(
             SOURCE.extractfile(name).read().decode()))
         for name in SOURCE.getnames()
         if name.startswith(f"{SOURCE_ROOT}/src/_skimage2/")
         and name.endswith((".py", ".pyx"))}
sweep = {k: v for k, v in sweep.items() if v}
print(f"{sum(sweep.values())} shape labels of the form (M, N, ...) in {len(sweep)} files")
```

The other modules carry a per-routine plan in the review and are not
mechanical. The sweep touches no arithmetic, so it is the lowest-risk work in
the port, and the largest by line count. Keep it out of the pull requests that
change signatures: a reviewer of a diff full of `(M, N)` to `(I, J)` does not
see a signature change inside it.

**A5. `channel_axis=` where the channel axis is assumed last.** Agreed on Zulip
and in the meeting: always offer `channel_axis=` rather than assume the last
axis. The review's list, as corrected, is seven functions in six files, each
with a channel-last assumption to remove:

```{code-cell} ipython3
site_table([
    ("set_color", "draw/draw.py", r"def set_color"),
    ("profile_line", "measure/profile.py", r"def profile_line"),
    ("profile_line branches on ndim == 3", "measure/profile.py", r"ndim == 3"),
    ("show_rag", "graph/_rag.py", r"def show_rag"),
    ("show_rag documents (M, N[, 3])", "graph/_rag.py", r"\(M, N\[, 3\]\)"),
    ("rag_mean_color", "graph/_rag.py", r"def rag_mean_color"),
    ("rag_mean_color documents (M, N[, ..., P], 3)", "graph/_rag.py",
     r"\(M, N\[, \.\.\., P\], 3\)"),
    ("quickshift", "segmentation/_quickshift.py", r"def quickshift"),
    ("active_contour", "segmentation/active_contour_model.py", r"def active_contour"),
    ("mark_boundaries", "segmentation/boundaries.py", r"def mark_boundaries"),
])
```

These are Group A only while the default reproduces today's behaviour. If any
of them changes output for a caller who does not pass the keyword, it moves to
Group B. Check each one.

**A6. `plane_axis=` where a plane axis is assumed.** The same treatment for
the functions that the review's plane survey finds treating one of three axes
specially. The same caveat about defaults applies.

Risk: low. A reviewer can check these by reading. A diff that touches no
arithmetic cannot change a number.

### Group B — the numbers change

These reverse coordinates today. There are 28 entries below, of which 16 are
the transform cluster.

Transform cluster (must move together). Section 10 covers the breaking change
that `warp` forces on users:

1. `warp` (2-D callable path)
2. `warp_coords`
3. `_warp_fast`
4. `matrix_transform`
5. `estimate_transform`
6. `ProjectiveTransform`
7. `AffineTransform` (`scale`, `shear`, `rotation`, `translation`)
8. `EuclideanTransform` (`rotation`, `translation`)
9. `SimilarityTransform` (`scale`, `rotation`, `translation`)
10. `PolynomialTransform` (the `x`/`y` formula in its docstring)
11. `PiecewiseAffineTransform`
12. `ThinPlateSplineTransform`
13. `FundamentalMatrixTransform`
14. `EssentialMatrixTransform`
15. `rotate` (`center`)
16. `swirl` (`center`)

Separable, one pull request each:

17. `hough_circle_peaks` — returns `accum, cx, cy, rad`
18. `probabilistic_hough_line` — returns `((x0, y0), (x1, y1))`
19. `hough_line`, `hough_line_peaks` — the angle refers to the display axes
20. `hough_ellipse` — fields `(accumulator, yc, xc, a, b, orientation)`
21. `CircleModel` — `params` is `(xc, yc, r)`
22. `EllipseModel` — `params` is `(xc, yc, a, b, theta)`
23. `points_in_poly`
24. `grid_points_in_poly`
25. `LineModelND.predict_x` / `predict_y` — the model is N-D and convention
    free, so no number changes; the review settles the replacement API at the
    10 March meeting. Deprecate both in favour of `predict`, with
    `predict_x(y)` becoming `predict(y, from_axis=1)[:, 0]` and `predict_y(x)`
    becoming `predict(x, from_axis=0)[:, 1]`. Rename the existing
    `predict(..., axis=)` argument to `from_axis=`. `CircleModel.predict_xy`
    and `EllipseModel.predict_xy` become `predict_coords`. `predict` keeps
    returning the full coordinate array rather than only the generated
    column: for `LineModelND` the output is N by D, and returning only the new
    column would force the caller to reassemble it. A GitHub search for
    `/\.predict_x\(/ AND skimage AND NOT path:skimage` found little outside
    use; that is a record of a search, not a computation here.
26. `structure_tensor(order=)`
27. `hessian_matrix(order=)` and `_hessian_matrix_with_gaussian`
28. `filters.rank.*` — `shift_x`, `shift_y`, shared by about 20 functions

Where each one is, at this commit:

```{code-cell} ipython3
site_table([
    ("17 hough_circle_peaks returns cx, cy", "transform/hough_transform.py",
     r"accum, cx, cy, rad"),
    ("18 probabilistic_hough_line returns (x0, y0)", "transform/hough_transform.py",
     r"\(\(x0, y0\), \(x1, y1\)\)"),
    ("20 hough_ellipse fields", "transform/hough_transform.py", r"yc, xc"),
    ("12 ThinPlateSplineTransform x, y formula", "transform/_thin_plate_splines.py",
     r"\bx\b.*\by\b"),
    ("23 points_in_poly takes (x, y)", "measure/pnpoly.py", r"Input points, ``\(x, y\)``"),
    ("26, 27 order : {'rc', 'xy'}", "feature/corner.py", r"order : \{'rc', 'xy'\}"),
    ("28 shift_x, shift_y", "filters/rank/generic.py", r"shift_x, shift_y : int"),
])
```

### Group C — angles

An angle has no meaning until the coordinate frame is fixed. Every angle
changes meaning when the frame changes, even when no line of code changes.
Treat angles as their own group, after Group B.

Two separate things move here: the **sign**, per decision D2, and for `rotate`
the **units**, per decision D6. They are independent, they affect the same
scalar argument, and both are silent.

* `rotate(angle=)` — sign **and** units: degrees today, radians after D6
* `swirl(rotation=)` — sign only; already radians, but undocumented (D6)
* `AffineTransform(rotation=)`, `EuclideanTransform`, `SimilarityTransform`
* `regionprops.orientation`
* `draw.ellipse(rotation=)`, `draw.ellipse_perimeter(orientation=)` — the
  review works `ellipse_perimeter` out in full, as the example for the whole
  of Group C. Today `orientation` is measured **clockwise from the second
  (`j`) axis**; after the port it is **anti-clockwise from the first (`i`)
  axis**. Both the reference axis and the direction change, and the two
  changes do not cancel. The conversion for a caller is a reflection, not a
  negation:

  $$\theta_2 = \pi / 2 - \theta_1$$

  The docstring hides this today: it says "clockwise" without saying from
  which axis, so a reader assumes the usual frame and gets a different
  ellipse. Carry the equivalence into the porting note, as the review drafts
  it.
* `EllipseModel` `theta`
* `hough_line` `theta`, `hough_ellipse` `orientation`
* `filters.gabor(theta=)`, `gabor_kernel(theta=)`
* `radon(theta=)`, `iradon`, `iradon_sart`, `order_angles_golden_ratio` — in
  degrees today, radians after D6
* `warp_polar`

## 4. Decisions to make before any code changes

These are API design decisions, not implementation details. Make them first,
write them down, then implement. Each one blocks a later stage.

Read **D7 first**. It has the last number because it was decided last, but it
sets the vocabulary of the other six, and it changes the size of the job.

### D1. Arity of coordinate arguments — DECIDED: coordinates become tuples

**Decision: fixed-arity functions take coordinate tuples, not one scalar per
axis.** D7 settles what the letters *are*; this settles how many arguments
carry them. Letters for the third and higher axes are then not needed, and the
arity problem goes with them.

This finishes a conversion that `draw` has half done. Today the module holds
both idioms, and two direct siblings disagree:

    disk(center, radius)                 # tuple
    circle_perimeter(r, c, radius)       # scalars

`disk`, `rectangle`, `rectangle_perimeter`, `set_color`, `polygon2mask` and
`line_nd` already take tuples or coordinate arrays. The list below is the
remainder.

| Now | Becomes | Group |
| --- | --- | --- |
| `line(r0, c0, r1, c1)` | `line(start, stop)` | A |
| `line_aa(r0, c0, r1, c1)` | `line_aa(start, stop)` | A |
| `bezier_curve(r0, c0, r1, c1, r2, c2, ...)` | `bezier_curve(p0, p1, p2, ...)` | A |
| `circle_perimeter(r, c, radius, ...)` | `circle_perimeter(center, radius, ...)` | A |
| `circle_perimeter_aa(r, c, radius, shape)` | `circle_perimeter_aa(center, radius, shape)` | A |
| `ellipse(r, c, r_radius, c_radius, ...)` | `ellipse(center, radii, ...)` | A |
| `ellipse_perimeter(r, c, r_radius, c_radius, ...)` | `ellipse_perimeter(center, radii, ...)` | A |
| `ellipsoid(a, b, c, ...)` | `ellipsoid(radii, ...)` | **B** |
| `ellipsoid_stats(a, b, c)` | `ellipsoid_stats(radii)` | **B** |
| `haar_like_feature(ii, r, c, width, height, ...)` | `haar_like_feature(ii, start, extent, ...)` | **B** |
| `draw_haar_like_feature(im, r, c, width, height, ...)` | `draw_haar_like_feature(im, start, extent, ...)` | **B** |
| `multiblock_lbp(ii, r, c, width, height)` | `multiblock_lbp(ii, start, extent)` | **B** |
| `draw_multiblock_lbp(im, r, c, width, height, ...)` | `draw_multiblock_lbp(im, start, extent, ...)` | **B** |
| `_shared/_geometry.py::polygon_clip(rp, cp, r0, c0, r1, c1)` | private; same shape | A |

Four of these are Group B, not Group A, because a number changes as well as a
name. `ellipsoid(a, b, c)` documents its semi-axes as x, y and z. The four
haar and LBP functions take `(r, c)` in array order and `(width, height)` in
imaging order **in the same call**; folding the pair into an `extent` in
array order reverses it. Keep those four out of the Group A pull requests, by
rule 4 of §6.

```{code-cell} ipython3
site_table([
    ("ellipsoid documents x, y, z semi-axes", "draw/draw3d.py", r"\bx\b.*\by\b.*\bz\b"),
])
```

Return values do not change. `line` keeps returning `(ii, jj)`, a tuple of
index arrays, because that is what indexes an array: `img[ii, jj]`. This
decision is about arguments.

**Three questions the decision forces.**

1. `polygon(r, c, shape)` and `polygon_perimeter(r, c, shape, clip)` take two
   *arrays*, not two scalars, so they are outside the decision as worded. But
   `polygon2mask(image_shape, polygon)` already takes an `(N, 2)` array, so
   the pair disagrees in the same way as `disk` and `circle_perimeter`.
   Recommendation: convert them too, to `polygon(coords, shape)`. Confirm.
2. `line(start, stop)` and `line_nd(start, stop)` get the same signature, and
   they are different algorithms. `line` is integer Bresenham; `line_nd`
   samples the segment with `np.linspace` and rounds each axis on its own.
   §12.3 measures how often they disagree, and §12 and §13 measure their
   symmetries: `line` is translation-invariant but not reversal-symmetric,
   `line_nd` the reverse. Recommendation: keep both for this port,
   cross-reference them, and record "merge them" as a separate proposal,
   because merging changes the output for the lines of §12.3 that disagree.
3. The user guide must still say that axis order in prose is positional, and
   that "first axis" means the first *spatial* axis when a `channel_axis` is
   given. Dropping the letters does not drop that obligation.

**Three more that the review finds.**

* `filters/lpi_filter.py::LPIFilter2D` takes an `impulse_response`
  **callable** that must accept `r` and `c` as separate vectors, and
  `filter_forward`, `filter_inverse` and `wiener` pass the same contract
  through. This is the only place in the list where the coordinate convention
  is imposed on code the *user* writes, so changing it breaks callables that
  no shim can adapt: we would change what we pass to a function we do not
  own. Either leave the callback contract alone and relabel only the
  documentation, or change it and accept a hard break with a migration note.
  Decide explicitly; do not let the sweep decide it.
* `morphology/footprints.py::_cross(r0, r1)` names axis *lengths*, not a
  coordinate, so it belongs to D7's relabelling and not here.
* `measure/profile.py::profile_line(src, dst)` and `flood(seed_point)` already
  take tuples. The review cites them as the pattern to converge on, not as
  work. `flood` is in `morphology/_flood_fill.py` and is also exported as
  `skimage.segmentation.flood`, so the review's spelling is a valid public
  path.

```{code-cell} ipython3
site_table([
    ("LPIFilter2D", "filters/lpi_filter.py", r"class LPIFilter2D"),
    ("flood", "morphology/_flood_fill.py", r"^def flood\("),
])
for public in (ski.segmentation.flood, ski.morphology.flood):
    print(f"{public.__module__}.flood is defined in",
          inspect.getsourcefile(public).split("site-packages/")[1])
```

**Cost.** Under the rejected option (a), a shim could rewrite parameter names
in the inherited docstring mechanically. Under (b) the Parameters section
changes shape, so each of the 13 shims must carry a hand-written docstring, as
in §5.4. Budget for that in Stage 1.

### D2. The sign of a rotation — DECIDED: follow the algebra

Let $P$ be the matrix that swaps the first two coordinates. For a homogeneous
2-D transform, $H_{ij} = P H_{xy} P$. For a rotation,

$$
P R(\theta) P =
\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}
\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}
=
\begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}
= R(-\theta).
$$

The first product swaps the rows of $R$, and the second swaps its columns.
Checked numerically over a full turn:

```{code-cell} ipython3
def rotation(theta):
    """2-D rotation matrix R(theta)."""
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


P = np.array([[0, 1], [1, 0]])
thetas = np.linspace(-np.pi, np.pi, 721)
print("max |P R(t) P - R(-t)| over 721 angles:",
      max(np.abs(P @ rotation(t) @ P - rotation(-t)).max() for t in thetas))
```

**Decision: a positive angle always turns axis 0 toward axis 1.** The algebra
governs; no constructor hides a sign.

Consequences, measured in §10.1:

* Today, in `(x, y)`, $R(\theta)$ turns *coordinates* clockwise on a
  `plt.imshow` display, because `y` points down the screen.
* After the flip, in `(i, j)`, the same $R(\theta)$ turns coordinates
  anticlockwise on the display.
* `warp` uses its map as the *inverse* map, so the *picture* turns the
  opposite way to the coordinates. Today a positive rotation gives an
  anticlockwise picture; after the flip it gives a clockwise picture.

So code of the form `warp(image, SomeTransform(rotation=theta))` turns the
picture the other way after the port. That is the intended result of the
decision.

**Open sub-decision: `rotate` and `swirl`.** `rotate(image, angle)` and
`swirl(image, rotation=...)` take an angle but no coordinate, apart from
`center`. `rotate` documents its angle as a *visual* direction, and the
inverse-map trick, not the parameter, hides the sign today:

```{code-cell} ipython3
site_table([("rotate: angle in degrees, counter-clockwise", "transform/_warps.py",
             r"Rotation angle in degrees")])
```

So they have a free choice inside decision D2:

* (i) Reimplement as `warp(image, Sim(rotation=theta))`. The picture
  reverses. Keeps the undocumented identity
  `rotate(theta) ~ warp(image, Sim(rotation=theta))`.
* (ii) Reimplement as `warp(image, Sim(rotation=-theta))`. `rotate(image, 30)`
  looks as it does today. Breaks that identity.

Recommendation: (ii). `rotate` has the widest user base in the module, its
promise is visual and can be kept honestly, and reversing it silently buys no
conceptual gain. Record the choice either way, because it is the difference
between a wide silent change and a narrow one.

### D3. `shear` and `scale` in `AffineTransform`

`scale` is a swap: `(sx, sy)` becomes `(s_axis0, s_axis1)`. `shear` needs a
definition: which axis shears toward which. Write the definition down before
the flip.

### D4. `order='rc'|'xy'` — DECIDED: remove it

`structure_tensor` and `hessian_matrix` are the only functions with an
explicit switch today. In SK2-API there is one convention, so the parameter
goes; it does not stay as `order='ij'`. Agreed on Zulip.

Two further points from the review.

**Make everything after `sigma` keyword-only** in both functions while the
signature is open.

**The two functions have different exposure.** A GitHub code search, excluding
copies of the skimage test suite, found:

| search | files |
| --- | --- |
| `/structure_tensor\(.*,.*["']xy["']/` | 6 |
| `/hessian_matrix\(.*,.*["']xy["']/` | 41 |

That is a record of a search, not a computation here. Five of the six
`structure_tensor` hits are one author's repositories (`nematic`,
`NematicTL`), and the sixth is a single project, so upstream pull requests
could clear that side.

The review says that "in neither case is the `order='xy'` case easy to pull
out with a helper function". On released code, an exact helper exists: run the
whole computation in the transposed frame and transpose back, reversing
`sigma` if it is a sequence. §14.3 gives it and measures it, and
`error_hessian_structure_tensor.Rmd` arrives at the same wrapper
independently. The obvious shim, reversing the returned list, is exact for
`structure_tensor` and not for `hessian_matrix` with
`use_gaussian_derivatives=True`, where it gets the mixed element wrong at the
border (§14.3).

**After the `hessian-refactor` branch, the obvious shim is exact.** The branch
builds each element in one pass per axis, so the result no longer depends on
the order of the axes (§14.2). If `hessian-refactor` merges first, both
functions take the reversal shim, and the transposed shim of §14.3 is not
needed.

### D5. `shift_x` / `shift_y` in `filters.rank`

Replace with one `shift` tuple in array order, or with `shift_axis0` /
`shift_axis1`. A tuple is closer to the rest of the API.

### D6. Angle units — DECIDED: radians

**Decision: `transform.rotate` and `transform.swirl` take radians.**

Most of the library already does: `measure/fit.py`, `filters/_gabor.py`,
`feature/orb.py`, `draw/draw.py`, the Hough modules, `feature/texture.py` and
the transform constructors document radians. Only two APIs use degrees:

| Function | Parameter | Units today |
| --- | --- | --- |
| `transform.rotate` | `angle` | **degrees** |
| `transform.swirl` | `rotation` | **radians already**, undocumented |
| `radon`, `iradon`, `iradon_sart`, `order_angles_golden_ratio` | `theta` | **degrees** |
| everything else carrying an angle | — | radians |

So the two named functions need different work.

**`rotate` changes units.** `rotate(image, 30)` becomes
`rotate(image, np.pi / 6)`. A caller who does not update gets a rotation
$180 / \pi \approx 57.3$ times too large, from a call that stays valid.
Together with the direction question of D2, this makes `rotate` the most
dangerous signature in the port: two independent silent changes to one scalar
argument.

**`swirl` changes nothing numerically.** Its `rotation` is already in radians,
which the docstring does not state. A full turn is a no-op only in radians:

```{code-cell} ipython3
small_camera = img_as_float(data.camera())[::4, ::4]
unswirled = swirl(small_camera, rotation=0)
for rotation_value, label_ in ((2 * np.pi, "2 pi"), (360, "360")):
    print(f"swirl rotation={label_}: max |difference from rotation=0| = "
          f"{np.abs(swirl(small_camera, rotation=rotation_value) - unswirled).max():.1e}")
```

The work here is to document the existing behaviour, not to change it.

#### A tripwire for stale degrees

This change, unlike the coordinate flip, has a usable heuristic: warn when the
angle is too large to be plausible in radians. For `rotate`, the test is
`abs(angle) > 2 * pi`. It catches every stale value above $2\pi \approx 6.283$
degrees, and nothing at or below it.

A stale value of $d$ degrees is read as $d$ radians, an effective rotation of
$d$ radians modulo a full turn. The error is the angle between that and the
intended $d$ degrees:

```{code-cell} ipython3
rows = []
for meant in (1, 5, 6.28, 45, 90, 180):
    read_as = np.degrees(meant) % 360
    error = abs(read_as - meant) % 360
    rows.append({"meant (deg)": meant, "read as (deg)": round(read_as, 1),
                 "error (deg)": round(min(error, 360 - error)),
                 "caught by abs(angle) > 2 pi": abs(meant) > 2 * np.pi})
display(pd.DataFrame(rows))
```

The warning catches the values that people type, 45 and 90 among them, where
the error is small enough to miss by eye. The band is not cleanly
complementary: near 6.28 degrees the error wraps back to 6 degrees, uncaught
and subtle.

**The catch rate cannot be measured from source.** A survey of 111 `rotate`
calls in public code found 9% passing a numeric literal; 61% passed a
variable, 27% an expression and 3% a random draw. That is a record of a
search, not a computation here. The code does not show the angles at run
time, so any claim about the fraction of real calls the warning catches has
no basis. Treat the heuristic as covering the common typed values, not as a
measured proportion. The same survey found `angle / np.pi * 180` repeatedly:
users converting radians to degrees in order to call `rotate`. For them the
change deletes a conversion.

For the `radon` family the same test is stronger. `theta` is an array that
spans most of a half turn, so a stale call passes values up to 180 where the
new maximum is $\pi$; and a radian `theta` does not exceed $\pi$, so the
warning cannot fire on a correct call. A stale call escapes only if its whole
span is below 6.3 degrees.

In both cases this is a warning and never an error.

#### The `radon` family

`radon`, `iradon`, `iradon_sart` and `order_angles_golden_ratio` take `theta`
in degrees today, and all move to radians. The change reaches past the
signatures, into the defaults, two `np.deg2rad` calls, the half turn in the
angle ordering, and the Cython:

```{code-cell} ipython3
site_table([
    ("theta documented in degrees", "transform/radon_transform.py", r"in degrees"),
    ("radon default theta = np.arange(180)", "transform/radon_transform.py",
     r"theta = np\.arange\(180\)"),
    ("iradon, iradon_sart default span of 180", "transform/radon_transform.py",
     r"np\.linspace\(0, 180"),
    ("np.deg2rad(theta) inside radon, iradon", "transform/radon_transform.py",
     r"deg2rad\(theta\)"),
    ("interval = 180 in order_angles_golden_ratio", "transform/radon_transform.py",
     r"interval = 180"),
    ("Cython converts degrees on entry", "transform/_radon_transform.pyx",
     r"theta / 180\."),
])
```

Two of those are easy to miss. The Cython takes **degrees** and converts on
entry, so `iradon_sart` hands it degrees with no Python-level `deg2rad` to
search for. And `order_angles_golden_ratio` holds no conversion at all: its
golden-ratio ordering is modulo a half turn, spelled `180`, which must become
`np.pi` or the ordering degrades without an error.

The defaults change representation but not meaning, so a caller who does not
pass `theta` sees no difference.

#### Audit against the tree

The review counts seven sites that take or return degrees at the API
boundary. The search below covers `deg2rad`, `rad2deg`, `np.degrees`,
`np.radians`, `/ 180` and the word "degree":

```{code-cell} ipython3
degree_pattern = re.compile(r"deg2rad|rad2deg|np\.degrees|np\.radians|/ ?180\b|degree",
                            re.IGNORECASE)
degree_files = {}
for name in SOURCE.getnames():
    if name.startswith(f"{SOURCE_ROOT}/src/_skimage2/") and name.endswith((".py", ".pyx")):
        hits = [i for i, text in enumerate(
                    SOURCE.extractfile(name).read().decode().splitlines(), 1)
                if degree_pattern.search(text)]
        if hits:
            degree_files[name.split("src/_skimage2/")[1]] = len(hits)
display(pd.Series(degree_files, name="matching lines").sort_values(ascending=False))
```

The search over-matches: "degree" also names the degree of a polynomial, and
`color/` implements standards specified in degrees. Read against the review,
the hits fall into the classes below. The genuine degrees are the work of D6;
the other classes are context.

*Genuine degrees, must change:* `rotate(angle)` and its `np.deg2rad(angle)`;
`radon`, `iradon`, `iradon_sart` and `order_angles_golden_ratio`; the Cython
conversion; and `_euler_rotation_matrix(degrees=False)`, which the review
counts as half a site.

```{code-cell} ipython3
site_table([
    ("rotate: np.deg2rad(angle)", "transform/_warps.py", r"deg2rad\(angle\)"),
    ("_euler_rotation_matrix has degrees=False", "transform/_geometric.py",
     r"def _euler_rotation_matrix"),
])
```

*Prose says degrees where the code is radians.* **Done — PR
[#8329](https://github.com/scikit-image/scikit-image/pull/8329).** No number
was wrong; the documentation was: the matrix docstrings of
`transform/_geometric.py` and `transform/_warps_cy.pyx` ("to rotate by theta
degrees clockwise" above a matrix in `cos(theta)`); `draw/draw.py` ellipse
prose and comment; `feature/texture.py`; `filters/_gabor.py`.

*Units not stated at all.* **Done — PR #8329.** `EllipseModel.theta` and
`swirl(rotation)`. `regionprops.orientation` states its unit by stating its
range, from $-\pi/2$ to $\pi/2$; it is the model for the other two.

*Degrees inside, nothing crossing the boundary.* Leave alone. HOG bins
gradient orientation in degrees (`feature/_hoghistogram.pyx`), and its public
`orientations` argument is a *count* of bins. CIEDE2000 is specified in
degrees, so the constants in `color/delta_e.py` implement the standard.

*Adjacent, not a units problem.* `hough_line_peaks(min_angle=10)` has an angle
name and the type `int`, but its unit is *bins*, so the angular separation it
enforces depends on how many angles the caller passed. Not part of D6, but it
belongs in the same review pass as `min_distance`:

```{code-cell} ipython3
site_table([("hough_line_peaks(min_angle=10)", "transform/hough_transform.py",
             r"min_angle=10")])
```

**The wording half is merged.** PR #8329, "DOC: note radians where missing, or
incorrect", branch `not-degrees`, covers every site in the two
documentation-only classes: seven files, all docstrings and comments, no
arithmetic. The remaining D6 work is the degrees-at-the-boundary sites. That
PR keeps the degrees gloss where it helps a reader — `_gabor.py` reads
"rotated by pi/2 radians (90 degrees)" — which is a better pattern than bare
substitution. It also leaves "clockwise" alone in the two matrix docstrings,
because the sense of rotation is D2's question, not D6's; do the same wherever
the two meet.

**The half site.** `transform/_geometric.py::_euler_rotation_matrix` has a
`degrees=False` keyword that lets the caller opt into degrees. Remove it. It
is private, it passes through to `scipy.spatial.transform.Rotation.from_euler`,
and a GitHub search for `/[ .]_euler_rotation_matrix\(/ AND NOT path:skimage`
found nobody calling it with `degrees=True`. Standardising on radians
throughout was agreed on Zulip.

### D7. Axis labels in prose and names — DECIDED: `i, j, k` and `I, J, K`

**Decision: axis-order labels wherever they serve; semantic labels only where
the semantics are the point, and then behind a keyword argument.**

This is the review's Policy section, and it sets the vocabulary of the rest
of this plan.

**The convention.** Upper case for the *length* of an axis, lower case for an
*index* into it. An array of two dimensions has shape `(I, J)`; `j` is a
variable that takes any value from `0` through `J - 1`. Refer to axes by their
lower-case letter — the `i` axis, not the `I` axis.

**Four rules, in order of application.**

1. **Drop `M` and `N` as axis labels.** They are ambiguous in the current tree
   and mean different things in neighbouring files. `rank.equalize` documents
   `([P,] M, N)`, where `M` and `N` must mean row and column because `P` has
   taken the plane; `watershed` documents `(M, N[, ...])`, where they can only
   mean `i` and `j`. A reader cannot tell which is meant without opening the
   source. Replace with `(I, J)`.
2. **Replace "row" and "column" with `i` and `j`** wherever they can be read
   strictly as axis order. The review's test is narrow: "row" stays only if it
   *always* means the first axis in practice, and "column" only if it always
   means the second. Otherwise both are semantic labels about how an image is
   displayed, and display is the caller's choice.
3. **Do not use "plane" at all.** Which axis is the plane is a field
   convention, not a fact: MB's own field puts the plane last, skimage's
   docstrings put it first. Use `i, j, k`, and where a function needs to know,
   take a `plane_axis=` keyword.
4. **Where semantics are unavoidable, say so.** State in the docstring that
   the function treats an axis specially, that this is the exception, and put
   the choice in a keyword argument — `channel_axis=` or `plane_axis=` — not
   in a positional convention.

**Why this is a decision and not a style note.** It changes what Group A
*means*. Group A was "the code is already in array order, only the prose is
wrong". Under D7 the prose target is `i, j`, not `row, col`, so the Group A
renames — `r0, c0, r1, c1` to `i0, j0, i1, j1`, `rr, cc` to `ii, jj` — are the
general rule, not a `draw`-module choice. It also adds a large mechanical
sweep that was not in scope before: Group A now carries the `(M, N)` to
`(I, J)` conversion that §3 counts.

**What it does not change.** Return values still index arrays, so `line` still
returns a tuple of index arrays and `img[ii, jj]` still works. D1 stands:
fixed-arity functions take coordinate tuples. D7 governs what the letters
*are*, D1 governs how many arguments carry them.

**Open point.** The review proposes phrasing for a channel axis but does not
settle it:

```rest
image : 3D array, representing 2D image, with channel axis, e.g (I, J, C)
    Use the `channel_axis` parameter to specify the array axis corresponding
    to color channels.
```

`C` is a semantic label by rule 3's own argument. It is defensible here
because the keyword names the axis, so `C` labels a length rather than
asserting a position. The wording needs one pass before the sweep starts,
because the sweep will copy it into every module it touches.

## 5. Mechanism

### 5.1 The main rule

`_skimage2` flips. The `skimage` shim adapts back.

This keeps the project policy: all real work is in `_skimage2`, and `skimage`
is a thin layer on top. It also keeps `tests/skimage` unchanged, which is the
proof that SK1-API did not move.

The `skimage` shim gets:

* an explicit `def` with the SK1 signature and the SK1 parameter names,
* its own docstring (see 5.4),
* a `@ski2_migration_decorator(...)` message, which also writes the migration
  guide entry (`doc/tools/write_migration_guide.py`),
* the coordinate adapter.

`skimage/feature/corner.py::corner_peaks` is the working example of this
shape.

### 5.2 The adapter for the transform cluster

For anything built on a homogeneous matrix, the adapter is exact and is one
line:

$$H_{xy} = P H_{ij} P, \qquad
P = \begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{pmatrix}.$$

$P$ is its own transpose and its own inverse, so the same form works for the
fundamental and essential matrices: $F_{xy} = P F_{ij} P$. Checked on a random
projective matrix, against swapping the coordinate columns on input and on
output:

```{code-cell} ipython3
P3 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
rng = np.random.default_rng(0)
H_ij = np.eye(3) + 0.1 * rng.standard_normal((3, 3))
ij = rng.uniform(0, 50, (100, 2))
direct = ProjectiveTransform(matrix=H_ij)(ij)            # H_ij on (i, j)
in_xy = ProjectiveTransform(matrix=P3 @ H_ij @ P3)(ij[:, ::-1])[:, ::-1]  # P H P on (x, y)
print("max |(P H P on swapped coordinates, swapped back) - H|:", np.abs(in_xy - direct).max())
```

For transforms without a matrix (`PolynomialTransform`,
`PiecewiseAffineTransform`, `ThinPlateSplineTransform`) the adapter reverses
the two coordinate columns on input and on output.

Put `_flip_coords` and `_flip_matrix` in `transform/_geometric.py` as private
helpers, and use them from both sides.

### 5.3 One exception: a private mode flag in `warp`

`warp` chooses a fast Cython path when `inverse_map` is a homography. A shim
that wraps `inverse_map` in a Python callable loses that path and makes SK1-API
much slower:

```{code-cell} ipython3
site_table([("warp chooses the fast Cython path", "transform/_warps.py",
             r"use fast Cython version")])
```

So `warp` and `warp_coords` keep a private, temporary keyword — for example
`_coords='ij'|'xy'` — used only by the `skimage` shim. Mark it as temporary,
and add it to `TODO.txt` for removal when SK1-API goes.

Use this exception only here. Everywhere else, adapt in the shim.

### 5.4 Docstrings

Today a shim that only re-exports shares the `_skimage2` docstring, and
`adapt_doctests` rewrites the import lines. It does not rewrite numbers.

Therefore: **every function in Group B or Group C gets a full, separate
docstring in its `skimage` shim.** Otherwise SK1 users read SK2 examples that
give the wrong answer.

This is the largest hidden cost in the plan. Groups B and C name about 30
functions; budget for about 30 docstrings. Make it a line in the checklist for
every flipped function (§8).

### 5.5 Renames in Group A

Group A changes parameter names, which is visible in SK2-API and must not be
visible in SK1-API. Callers mostly pass these parameters by position
(`draw.line(r0, c0, r1, c1)`), so the shim is a two-line pass-through.

Add a small `rename_params` helper to `skimage/_migration.py` for the keyword
cases, so that we do not write the same wrapper 40 times. It maps SK1 names to
SK2 names silently, or with `PendingSkimage2Change` when the name is one that
users type often.

## 6. Rules that keep the tree testable

These rules make each pull request easy to review and hard to get wrong.

1. **`tests/skimage` is read-only.** If a pull request in this programme
   changes a file under `tests/skimage`, that is a defect until proven
   otherwise, and the pull request description must explain it. This is the
   best single guard against a silent SK1 change.
2. **`tests/skimage2` changes in the same pull request as the flip.** The
   updated test is the specification of the new behaviour. A reviewer reads
   the test diff to see which numbers moved.
3. **Add a mirror test for every flipped name.** In `tests/skimage`, assert
   that the SK1 result equals the flipped SK2 result:

       assert_allclose(ski.f(xy_in), flip(ski2.f(flip(xy_in))))

   These tests are cheap, they catch adapter errors directly, and they go with
   the shims.
4. **One group per pull request.** Never mix a rename (Group A) with a flip
   (Group B) in one pull request. A rename diff contains no arithmetic.
5. **Run the `_skimage2` doctests.** `pytest --doctest-plus --pyargs _skimage2`
   is part of the acceptance for every stage, because the flip changes printed
   output in examples.
6. **Keep `test_public_skimage_api` green.** The frozen SK1 API snapshot must
   not move.
7. **Use transpose invariance to decide whether an axis is special.** This is
   the review's tool for the plane survey, and it settles by measurement a
   question that is otherwise settled by reading. For a 3-D input `img`, run
   `res = func(img)`; then run `res_t = func(img.transpose(ordering))` for an
   `ordering` other than `(0, 1, 2)` and un-transpose with
   `np.argsort(ordering)`. If the two agree, the function treats no axis
   differently, so it needs neither `plane_axis=` nor a semantic label. If they
   disagree, the function has a convention inside it and needs a plan.
   `slic_3d_axes.ipynb` and `ridges_3d_axes.ipynb` in the review are worked
   examples. Record the result per function; a "no" closes the question as
   well as a "yes".
8. **Add a 180-degree check, because transposition cannot see a shift along
   the diagonal.** Transposing swaps the two axes. An output displaced by the
   same amount on both axes, such as $(+1, +1)$, is unchanged by that swap, so
   it passes rule 7. Reversing every axis turns a shift of $+d$ into $-d$, so
   the shift shows:

       assert_allclose(func(img), func(img[::-1, ::-1])[::-1, ::-1])

   The check holds for any filter whose kernel is symmetric under a
   180-degree rotation. A Gaussian derivative of total order $n$ changes by
   $(-1)^n$ under that rotation, so the check holds for every element of the
   Hessian. On the released `hessian_matrix_det(approximate=True)`, at
   `sigma=3` on `coins`:

```{code-cell} ipython3
coins = img_as_float(data.coins())
released_det = lambda image: hessian_matrix_det(image, sigma=3)
print(f"rule 7, transpose:  {transpose_error(released_det, coins):.1e}")
print(f"rule 8, half turn:  {half_turn_error(released_det, coins):.1e}")
```

Rule 7 passes and rule 8 fails. §16 gives the cause and measures it over more
images and scales.

## 7. Stages

Each numbered item is one pull request unless the text says otherwise.

### Stage 0 — decisions and scaffolding

0.1 Write the convention document. Record D1 to D5 with the reasoning, in a
    short SKIP or a page under `doc/source/user_guide/`, so that later pull
    requests can cite one place. **Blocking.**
0.2 Add `_flip_coords` and `_flip_matrix` to `transform/_geometric.py`, with
    tests. No caller yet.
0.3 Add `rename_params` to `skimage/_migration.py`, with tests.
0.4 Optional: add `tools/check_coord_names.py`, which fails when a module on a
    "done" list uses `x`, `y`, `row`, `col`, `rr`, `cc` as a coordinate name.
    Start with an empty done list and add modules as stages land.

### Stage 1 — Group A renames

No numbers change in any of these.

1.1 `draw`: fold the scalar coordinates of `line`, `line_aa`,
    `bezier_curve`, `circle_perimeter`, `circle_perimeter_aa`, `ellipse` and
    `ellipse_perimeter` into tuples, per decision D1. Signatures change;
    results do not. The largest and most visible change in Stage 1.
1.2 `feature` keypoints, blobs and descriptors.
1.3 `measure` prose: `find_contours`, `regionprops`, `moments`, `profile_line`.
1.4 `graph`, `segmentation`, `registration`, `morphology`, `util` prose.
1.5 `CONTRIBUTING.rst` and `doc/source/user_guide/numpy_images.rst`. The
    review names both edits. In `CONTRIBUTING.rst`, the line

    > Refer to array dimensions as (plane), row, column, not as x, y, z.

    contradicts D7 and goes, with the coordinate-conventions section it points
    at in the user guide, which teaches plane conventions. Also change

    > use ``image : ndarray of shape (M, N)`` and then refer to ``M`` and ``N``

    to `(I, J)`, referring to `I` and `J`. Do this **before** the sweep in
    1.6: it is the document that contributors read, and while it says
    `(M, N)` the sweep undoes the project's own advice.
1.6 The `(M, N)` to `(I, J)` shape-label sweep, per Group A item A4. Split by
    subpackage so that no single pull request is unreviewable, and keep each
    one free of signature changes.
1.7 Add `channel_axis=` to the seven functions of A5 that assume the channel
    axis is last, and `plane_axis=` per A6. Confirm for each that the default
    reproduces current behaviour; any that does not belongs in Group B and
    leaves Stage 1.

### Stage 2 — remove the existing convention switch

2.1 Remove `order='xy'` from `structure_tensor`, `hessian_matrix` and
    `_hessian_matrix_with_gaussian`. Keep `order=` in the SK1 shim.

    Self-contained, and a good place to prove the shim pattern of §5.1 before
    the large stages. On released code the two functions need different
    shims, and one of them exposes a bug (§14). After the `hessian-refactor`
    branch merges, the bug is gone and both functions take the same reversal
    shim (§14.3). Merge that branch first.

### Stage 3 — isolated flips

Any order. Each is independent of the others.

3.1 `measure.points_in_poly` and `grid_points_in_poly`.
3.2 `measure.CircleModel` and `EllipseModel`; rename
    `LineModelND.predict_x` / `predict_y`.
3.3 `transform.hough_circle_peaks` and `probabilistic_hough_line`.
3.4 `transform.hough_ellipse` field order and names.
3.5 `filters.rank` `shift_x` / `shift_y` (per D5).
3.6 `draw.ellipsoid` and `ellipsoid_stats`: fold `a, b, c` into `radii` and
    reverse them, because the docstring documents them as x, y, z.
3.7 `haar_like_feature`, `draw_haar_like_feature`, `multiblock_lbp` and
    `draw_multiblock_lbp`: fold `r, c` into `start` and `width, height` into an
    array-order `extent`. These four mix both conventions in one call today,
    so the tuple change and the flip cannot be separated.
3.8 `draw.line_nd`: round half up instead of half to even, per §13.3. This
    also fixes the disconnected output that `_round_safe` misses on a
    descending axis (§12.2), so it is a defect fix as well as a convention
    change.
3.9 `draw.line` and `line_aa`: normalise the endpoint order, per §13.3.

### Stage 4 — the transform cluster

This is the one part that cannot be split by function. Split it by kind of
change instead.

4.1 **Refactor only, no behaviour change.** Route every place that reverses
    coordinates through the Stage 0 helpers. Correct the docstrings that
    disagree with the code: `warp_coords` documents `(row, col)` pairs, and
    so does the comment above the line that builds them as `(col, row)`.
    Add tests that pin the present difference between 2-D and N-D, so that
    the flip shows clearly in the next diff.

```{code-cell} ipython3
site_table([
    ("warp_coords docstring: (row, col) pairs", "transform/_warps.py",
     r"each element is a ``\(row, col\)`` pair"),
    ("warp_coords comment: (row, col) pairs", "transform/_warps.py",
     r"# Reshape grid coordinates into a \(P, 2\) array of \(row, col\)"),
    ("warp_coords code: (cols, rows) grid", "transform/_warps.py",
     r"np\.indices\(\(cols, rows\)"),
])
```

4.2 **The flip.** Change `warp_coords` to build `(i, j)`, change `_warp_fast`
    to call `transform_func(tfr, tfc, ...)`, change the named constructor
    parameters, and change the `rotate` and `swirl` centres. Add the private
    `_coords` keyword of §5.3 and the SK1 adapters. Update
    `tests/skimage2/transform/test_geometric.py` and `test_warps.py`.
4.3 **The rest of the transform classes.** `PolynomialTransform` formula,
    `PiecewiseAffineTransform`, `ThinPlateSplineTransform`,
    `FundamentalMatrixTransform`, `EssentialMatrixTransform`.
4.4 **In-tree users.** `registration/_optical_flow.py`,
    `transform/radon_transform.py`, `filters/_window.py`, `measure/fit.py`.

Stage 4.2 is the highest-risk pull request in the programme. Write the mirror
tests of rule 3 of §6 *before* the flip, in Stage 4.1, so that they fail
loudly if the adapter is wrong.

### Stage 5 — angles

Only after Stage 4 lands, because an angle has no meaning until the frame is
fixed. Apply decision D2.

PR [#8329](https://github.com/scikit-image/scikit-image/pull/8329) does the
documentation-only part of this stage. It covers 5.1a's "document that
`rotation` is in radians", the `EllipseModel.theta` half of 5.3, and all of
5.5's wording; those items are now sign-and-frame work only. Rebase on it
rather than edit the same docstrings again.

5.1 `rotate`: the direction, per D2, and degrees to radians, per D6. Also the
    `rotation` parameter of the matrix transforms. One migration guide entry
    covers both changes, because a reader who fixes only one is still wrong.
5.1a `swirl`: the direction question of D2. No numeric change.
5.2 `regionprops.orientation`.
5.3 `draw.ellipse` and `draw.ellipse_perimeter`; `EllipseModel.theta`.
5.4 `hough_line`, `hough_ellipse`, `warp_polar`.
5.4a The `radon` family: `radon`, `iradon`, `iradon_sart` and
    `order_angles_golden_ratio` from degrees to radians, including the
    defaults, the two `np.deg2rad` calls, the `interval = 180` of the angle
    ordering, and the two conversions inside `_radon_transform.pyx`. See D6.
5.5 `filters.gabor` and `gabor_kernel`. Check whether anything beyond wording
    is needed once the frame is fixed.

### Stage 6 — close out

6.1 Turn on `tools/check_coord_names.py` for the whole `_skimage2` tree.
6.2 Review the migration guide as a whole document, not as a set of
    fragments.
6.3 Port `doc/examples` to SK2-API. This is a large job on its own, and it is
    neither blocked by, nor blocking, the stages above.
6.4 Record the removal of the private `_coords` keyword in `TODO.txt`.

## 8. Checklist for one flipped function

Use this for every name in Group B and Group C.

- Flip the `_skimage2` implementation.
- Rewrite the `_skimage2` docstring: parameters, returns, prose, and the
  doctest output values.
- Update `tests/skimage2`, with the expected values changed by hand, not by
  copying the new output.
- Write the `skimage` shim with the SK1 signature and SK1 parameter names.
- Give the `skimage` shim its own docstring with the SK1 values.
- Write the `@ski2_migration_decorator` message so that it reads well both as
  a warning and as a migration guide entry.
- Add a mirror test in `tests/skimage`.
- Leave `tests/skimage` otherwise unchanged.
- Confirm that `pytest --doctest-plus --pyargs _skimage2` passes.
- Confirm that `pytest --doctest-plus --pyargs skimage` passes.
- Update any in-tree caller in `_skimage2`.
- Run the checks of rules 7 and 8 of §6 on an asymmetric, non-square image.

## 9. Risks

**Silent numeric change for users who port to SK2-API.** See §10.

**Silent numeric change in SK1-API.** The largest risk. Rule 1 of §6
(`tests/skimage` is read-only) and the mirror tests control it.

**Symmetric test data.** Many existing tests use square images and symmetric
shapes, which pass under either convention. Before Stage 4.2, check the
transform tests for symmetry and make the fixtures asymmetric where they are
not. A test that cannot fail is worse than no test. §14.4 and §16 show two
cases of a check that a symmetric fixture, or the wrong symmetry, makes blind.

**Angle sign missed.** A coordinate flip changes every angle in the library,
including angles in functions that no pull request touched. Stage 5 makes this
explicit, but a function can still be forgotten. The Group C list in §3 is the
register; keep it up to date.

**Only one of the two `rotate` changes applied.** Its `angle` moves in sign
(D2) and in units (D6). A user who reads the release notes and fixes only the
units still gets a picture rotated the wrong way, and one who fixes only the
sign is out by a factor of $180 / \pi$. Neither raises. Describe the two
together, in one migration entry and one release note, never as separate
bullets.

**Lost fast paths.** A shim that wraps a transform in a plain callable makes
SK1 `warp` much slower. §5.3 avoids this. Add a benchmark check to Stage 4.2.

**Docstring drift.** Once a shim owns its docstring, the two copies can
diverge over time. Accept this: the shims are temporary, and SK1-API is
frozen, so its docstrings should not need to change.

## 10. The `warp` breaking change

`warp` is where the convention lives, so `warp` is where users break. The same
call, with the same arguments, gives a different picture before and after the
port, and it does not raise. This section measures who breaks and proposes how
to answer it.

### 10.1 Measured confirmation of D2

The test image is a bar in the upper-left quadrant of a 41 x 41 array, so that
any rotation shows. Its *bearing* is the angle of its centroid about the image
centre, measured anticlockwise on the screen from the `j` axis.

```{code-cell} ipython3
bar = np.zeros((41, 41))
bar[8:12, 6:18] = 1


def bearing(image):
    """Anticlockwise screen angle, degrees, of the centroid about the centre."""
    rr, cc = np.nonzero(image > 0.5)
    centre = (np.array(image.shape) - 1) / 2
    return np.degrees(np.arctan2(-(rr.mean() - centre[0]), cc.mean() - centre[1])) % 360


def rotate_ij(image, theta_degrees):
    """Inverse map R(theta) applied to (i, j) column vectors about the centre."""
    t = np.deg2rad(theta_degrees)
    centre = (np.array(image.shape) / 2 - 0.5)[:, None]
    ij = np.indices(image.shape).reshape(2, -1)
    source = rotation(t) @ (ij - centre) + centre
    return ndi.map_coordinates(image, source, order=1).reshape(image.shape)


turned = rotate(bar, 30, order=1)
print(f"bearing of the bar {bearing(bar):.1f} deg; after rotate(+30) {bearing(turned):.1f} deg")
print("rotate(+30) equals rotate_ij(+30):", np.allclose(turned, rotate_ij(bar, 30), atol=1e-6))
print("rotate(+30) equals rotate_ij(-30):", np.allclose(turned, rotate_ij(bar, -30), atol=1e-6))
```

`rotate(+30)` turns the picture anticlockwise on the screen. `rotate_ij`
applies $R(\theta)$ to `(i, j)` column vectors and uses it as the inverse map,
which is what SK2 `warp` will do with `SimilarityTransform(rotation=theta)`.
It equals `rotate` only with the sign reversed, so the picture turns the other
way, and the numeric bridge between the two worlds is $\theta \to -\theta$, as
$P R(\theta) P = R(-\theta)$ predicts.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), layout="constrained")
panels = [(bar, "bar"), (turned, "rotate(+30), today"),
          (rotate_ij(bar, 30), "R(+30) on (i, j), after the port")]
for ax, (image, title) in zip(axes, panels):
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
    ax.plot(20, 20, "+", color=COLOURS["branch"], markersize=10)
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
```

### 10.2 Which inputs break, and which we can detect

`warp(image, inverse_map)` accepts five kinds of input. They do not carry the
same risk.

| Input kind | Broken by the flip? | Can we detect it? |
| --- | --- | --- |
| SK2 transform object, or its `.inverse` | Yes | Only when the object came from `skimage` (SK1) |
| Bare `(3, 3)` ndarray | Yes | No, while we still accept it |
| Plain callable | Yes | No |
| `(D, ...)` coordinate array | **No** | n/a — already array order |
| `map_args` for the callable | Yes, indirectly | No |

The `warp` calls that the gallery executes, with the map argument of each,
classified by the expression or by its assignment in the same file:

```{code-cell} ipython3
def warp_maps(source):
    """(map expression, its assignment, kind) for each warp call in `source`."""
    tree = ast.parse(source)
    functions = {d.name for d in ast.walk(tree) if isinstance(d, ast.FunctionDef)}
    assigned = {t.id: ast.unparse(a.value) for a in ast.walk(tree)
                if isinstance(a, ast.Assign) for t in a.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)) != "warp":
            continue
        arg = node.args[1] if len(node.args) > 1 else next(
            k.value for k in node.keywords if k.arg == "inverse_map")
        expr = ast.unparse(arg)
        resolved = assigned.get(expr.split(".")[0], "")
        if expr in functions or isinstance(arg, ast.Lambda):
            kind = "callable"
        elif "np.array" in expr or "np.indices" in expr:
            kind = "coordinate array"
        else:
            kind = "transform object"
        yield expr, resolved[:45], kind


gallery_warps = pd.DataFrame(
    [(name, *row) for name, source in EXAMPLES.items() for row in warp_maps(source)],
    columns=["file", "map", "assigned from", "kind"])
display(gallery_warps)
display(gallery_warps["kind"].value_counts())
```

The map of `plot_stitching.py` is a transform composed with `.dot`; the rest
resolve to a transform constructor or estimate. One more gallery file teaches
the callable form without calling it: `plot_swirl.py` shows `warp(image,
shift_left)` in its prose, in an rST code block.

```{code-cell} ipython3
print([line_ for line_ in EXAMPLES["transform/plot_swirl.py"].splitlines()
       if "warp(" in line_])
```

Field data agrees, and adds one thing the gallery misses. A survey of public
GitHub code, with the method of §10.7, gave, per repository:

| Form | Repositories | 95% interval | Broken by the flip? |
| --- | --- | --- | --- |
| Transform object or `.inverse` | 74.8% | 68.4 - 80.2 | Yes, silently |
| Coordinate array | 14.1% | 10.0 - 19.5 | **No** |
| Bare `(3, 3)` matrix | 10.2% | 6.8 - 15.1 | Yes, silently |
| Plain callable | 9.2% | 6.0 - 14.0 | Yes, silently |

That table is a record of a search, not a computation here. Percentages are of
206 repositories and sum above 100, because a repository may use more than one
form. By call site (n = 369) the split was 72.4, 10.8, 9.8 and 7.0 percent.

Two conclusions change the weight of the proposals in §10.5:

* The bare-matrix form is **not** negligible, although the gallery has no
  example of it. About one repository in ten passed a raw `(3, 3)` array,
  usually as `np.linalg.inv(H)` or `np.vstack([rot_mat, [0, 0, 1]])`. Refusing
  it (M2) therefore makes a real, silent failure loud.
* About one repository in seven used the coordinate-array form, which the
  flip does not touch.

The survey also found user code that performs the conjugation of §5.2 by hand.
Two unrelated repositories build the matrix they pass to `warp` as
`T[[1, 0, 2], :][:, [1, 0, 2]].T`, one of them with the comment "inverte righe
e colonne". That is $P T P$ written out, to bridge array order and imaging
order: evidence that the present convention makes users do the work that this
port removes.

### 10.3 The part we cannot fix

No mechanism catches a user who ports a correct SK1 program to SK2-API by
changing only the import. The arguments stay valid; only their meaning moves.

That is by design, and it is the reason SKIP-4 chose a new package instead of
a major version. Importing `skimage2` is a deliberate act, and the migration
guide is the contract for what that act means. So the goal is not to make the
change impossible to get wrong. The goal is to make every *reachable* failure
loud, and to make the remaining work mechanical.

### 10.4 Code that the port simplifies

For a large class of real code the port **removes** a coordinate swap rather
than adding one.

The point sources in scikit-image already return array order:
`corner_peaks`, `ORB.keypoints`, `blob_log`, `find_contours`,
`regionprops.centroid`, `peak_local_max`. So today, code that feeds detected
points into a transform and then warps an image must reverse something
somewhere.

`doc/examples/transform/plot_matching.py` shows this in the gallery. It fits
an `AffineTransform` to `corner_peaks` output, which is `(row, col)`, then
prints the ground-truth transform, which was applied to the image in
`(x, y)`:

```{code-cell} ipython3
matching = EXAMPLES["transform/plot_matching.py"].splitlines()
start = next(k for k, line_ in enumerate(matching) if "tform.scale[1]" in line_)
end = next(k for k, line_ in enumerate(matching) if "-tform.rotation" in line_)
print("\n".join(matching[start:end + 1]))
```

The swapped indices and the `-tform.rotation` are $P H P$ written out by hand
in a user-facing example. After the port all of it goes, and the example reads
straight.

This gives the migration guide its headline: **if your code reverses
coordinates between a detector and a transform, delete the reversal.** It also
gives a search target: `[:, ::-1]` or `[::-1]` near a transform or `warp` call.

### 10.5 Proposed mitigations

**M1. Distinct types, and cross-package rejection. Recommended; do it.**

After Stage 4.2, `skimage.transform.AffineTransform` and
`skimage2.transform.AffineTransform` are different classes. Use that:

* `skimage2.transform.warp` raises `TypeError` on an SK1 transform object.
* `skimage.transform.warp` raises `TypeError` on an SK2 transform object.

Each message names the class it got, the class it wanted, and the guide. This
catches every partly-ported file, which is the most common real state of a
codebase in migration. Cost: a few lines and a message.

**M2. Refuse a bare `(3, 3)` ndarray in SK2. Recommended; do it.**

Today `warp` guesses that a `(3, 3)` array is a homography. Its own docstring
admits the collision:

```{code-cell} ipython3
site_table([("warp docstring: (3, 3) is a homography", "transform/_warps.py",
             r"interpreted as a homogeneous")])
```

In SK2, require `ProjectiveTransform(matrix)`. A silent case becomes a loud
one, and an acknowledged defect goes.

**M3. Give callables their own keyword. Recommended, but it is a scope
decision.**

Keep `inverse_map` positional for transform objects and coordinate arrays. Add
a keyword-only `coord_func=` for callables. Then `warp(image, my_func)` — the
form that `plot_tps_deformation.py` executes and `plot_swirl.py` teaches —
raises:

    TypeError: `inverse_map` does not accept a callable.  Pass it as
    `coord_func=`.  `coord_func` now receives coordinates in array
    (i, j) order, not (x, y).  See <migration link>.

This is the only proposal that makes the fully silent callable case loud. It
also has its own design merit: `inverse_map` means four different things
today, which is why its docstring needs six paragraphs.

It goes beyond a pure coordinate change, so it needs a separate decision. If
it is rejected, the callable case stays silent and the guide is the only
defence.

**M4. An exact conversion recipe, plus a converter in the old package.
Recommended; do it.**

The guide gives a mechanical rule per input kind, not prose:

| You have | Write |
| --- | --- |
| matrix `H` | `P @ H @ P`, `P = [[0,1,0],[1,0,0],[0,0,1]]` |
| `translation=(tx, ty)` | `translation=(ty, tx)` |
| `scale=(sx, sy)` | `scale=(sy, sx)` |
| `rotation=theta` | `rotation=-theta` |
| `shear=...` | per decision D3 |
| `src`, `dst` point arrays | drop any `[:, ::-1]` |
| a callable `f(xy)` | swap the two columns in and out, or delete an existing swap |

Ship `skimage.transform.to_skimage2(tform)` as an exact converter. Put it in
`skimage`, the package that goes away, so it never enters SK2-API and it goes
with the shims.

**M5. A migration checker. Useful, not sufficient.**

A `tools/` script, or a set of `ruff` rules, that flags `warp(` calls,
transform constructors with `rotation=`, `translation=`, `shear=` or
`scale=`, and `[:, ::-1]` near either. It cannot be complete, because the
change is semantic. It is cheap and it points people at the right lines.

**M6. Tell users their tests will not catch it. Do it, in the guide.**

Symmetric images, square arrays, and angles of 90 or 180 degrees all pass
under either convention. The guide says plainly: use an asymmetric fixture,
and look at one output picture. The same warning applies to our own test
suite — see "Symmetric test data" in §9.

### 10.6 What this adds to the stages

* Stage 0: add the D2 sub-decision on `rotate` and `swirl`, and the scope
  decision on M3.
* Stage 4.1: audit the transform tests for symmetric fixtures, and make them
  asymmetric before the flip.
* Stage 4.2: implement M1 and M2 in the same pull request as the flip, so that
  no released state has the silent form.
* Stage 4.2: write the M4 recipe as the migration guide entry for `warp`. This
  is the most important guide entry in the port.
* Stage 4.3 or a separate pull request: implement M3, if accepted.
* Stage 6: M5, the checker.

### 10.7 Method for the field survey

The numbers of §10.2 come from this search. It is recorded so that they can
be challenged or repeated; nothing in this section runs here.

1. **Corpus.** GitHub code search API, two queries: `"from skimage.transform
   import warp" language:python` (1788 files reported) and `"transform.warp"
   language:python` (4704). Five pages of 100 from each, merged and
   deduplicated: 886 distinct files in 709 repositories.
2. **Remove copies of scikit-image (29% of hits).** Files owned by the
   `scikit-image` organisation, files inside a `skimage/<subpackage>/` source
   tree (vendored copies and ports such as `cupyimg`), files under
   `site-packages` or similar, and copies of our own gallery examples. Left 627
   files in 547 repositories.
3. **Fetch.** 458 of the 627 files retrieved; the rest were stale index
   entries returning 404. The loss should be unrelated to calling style.
4. **Extract.** Parenthesis-balanced parsing of every `warp(` call, taking the
   map argument either by position or from `inverse_map=`. 483 call sites.
5. **Classify.** By the map expression, resolving bare names through their
   assignment in the same file. The 86 that stayed unresolved were read by
   hand.
6. **Remove two further contamination classes found during the work.**
   Duplicated vendored files, by content hash, so a widely copied module counts
   once (90 sites; TensorLayer's `prepro.py` appears in about 15 repositories
   and micasense's `imageutils.py` in three). Library pass-throughs, where the
   map argument is the enclosing wrapper's own parameter and so carries no
   information (11 sites).
7. **Base for the estimate.** 369 call sites in 206 repositories. 13 sites
   (3.4%) stayed indeterminate and are excluded.

**Validation.** 18 call sites drawn at random and checked by hand: 18 correct.
Whole-index co-occurrence counts agree with the sample — files importing
`warp` that also contain `map_args` numbered 268 of 1788 (15.0%, an upper
bound on the callable form, against 9.2% measured); `np.linalg.inv` 453
(25.3%, an upper bound on the matrix form, against 10.2%); `np.indices` 249
(13.9%, an upper bound on the coordinate-array form, against 14.1%, so that
one may be slightly high).

**Limits, in order of size.**

* GitHub code search ranks by relevance, not at random. The 886 sampled files
  are not a random sample of the population, and probably lean toward
  well-known repositories. This is the largest source of error, and it is
  larger than the quoted intervals, which describe sampling noise only.
* Only default branches of public, indexed repositories. No private or
  industrial code, which is where most maintained downstream code lives.
* The API's `total_count` is approximate.
* The queries miss `from skimage import transform as tf` followed by
  `tf.warp(...)` when the file contains neither literal string.
* Public GitHub over-represents student work, tutorials and paper code. Read
  the numbers as the shape of usage, not as a precise census.

## 11. N-D warping, and the shape of the `warp` API

A later requirement: accept a `(4, 4)` matrix for a 3-D image, and more
generally support N-D warping. This section reports what `warp` does in N-D
today, and what that means for the input kinds of §10.2.

### 11.1 `warp` is 2-D only, and in 3-D it fails silently

A single bright voxel in an `(8, 9, 10)` volume, and a translation of one step
along axis 0:

```{code-cell} ipython3
volume = np.zeros((8, 9, 10))
volume[4, 4, 4] = 1
M4 = np.eye(4)
M4[0, 3] = 1


def outcome(call):
    """What `call()` returns or raises, in a few words."""
    try:
        out = call()
    except Exception as err:  # Record the error, which is the result.
        return f"{type(err).__name__}: {str(err).splitlines()[0][:50]}"
    found = np.argwhere(out > 0.5).tolist()
    return f"voxel at {found}" if found else "all-zero array, no error"


coords = np.indices(volume.shape).astype(float)
coords[0] += 1
display(pd.DataFrame({"call": [
    "warp(vol, AffineTransform(matrix=M4), order=1)",
    "warp(vol, AffineTransform(matrix=M4), order=0)",
    "warp(vol, M4)",
    "warp(vol, coords), coords shifted by +1 on axis 0",
    "ndi.affine_transform(vol, M4)"], "result": [
    outcome(lambda: warp(volume, AffineTransform(matrix=M4), order=1)),
    outcome(lambda: warp(volume, AffineTransform(matrix=M4), order=0)),
    outcome(lambda: warp(volume, M4)),
    outcome(lambda: warp(volume, coords, order=0)),
    outcome(lambda: ndi.affine_transform(volume, M4, order=0))]}))
```

The coordinate-array call and `scipy.ndimage.affine_transform` both map each
output coordinate to an input coordinate one step further along axis 0, and
both put the voxel in the same place. The transform-object call at `order=1`
returns zeros without an error. The cause:
`warp` reads `image.ndim == 3` as "2-D with channels", loops over the last
axis, and hands the `(4, 4)` matrix to `_warp_fast`, which reads the first nine
of its sixteen values as a `(3, 3)` homography. Every output coordinate then
falls outside the image, so the result is empty.

So N-D support is not a new input kind to add. It does not exist, and its
absence is mishandled rather than reported. **This is a live bug, independent
of the port. Confirm it against a release and file it separately.**

### 11.2 Matrices and coordinate arrays are not ambiguous

The premise that a `(3, 3)` array must be guessed at does not hold. For a
spatial dimensionality $S$:

* a homogeneous matrix has shape $(S + 1, S + 1)$;
* a coordinate array has `shape[0]` $= S$.

The leading axis differs by one, at every dimensionality. Today's ambiguity
comes from the hard-coded test `inverse_map.shape == (3, 3)`, which does not
look at the image. The docstring caveat of M2 describes that defect, not an
inherent conflict.

The real ambiguity is $S$ itself, because `warp` has no `channel_axis` and so
guesses that a 3-dimensional array is 2-D plus channels. That guess is what
breaks 3-D. Adding `channel_axis`, which `warp_polar` and most of skimage2
already have, settles $S$ and removes the guess.

### 11.3 The flip is what unblocks N-D

`warp_coords` is 2-D only *because of* the imaging convention. Its
`np.indices((cols, rows))`, its `.swapaxes(1, 2)` and its two `_stackcopy`
calls exist only to undo the reversal. In array order the whole body is three
lines and carries no dimensionality assumption:

```{code-cell} ipython3
def warp_coords_ij(coord_map, shape, dtype=np.float64):
    """`warp_coords` in array order: any number of dimensions."""
    coords = np.indices(shape, dtype=dtype).reshape(len(shape), -1).T
    return coord_map(coords).T.reshape((len(shape),) + tuple(shape))
```

Against `scipy.ndimage.affine_transform`, for random affine matrices in 2-D,
3-D and 4-D:

```{code-cell} ipython3
rows = []
for ndim in (2, 3, 4):
    shape = (6, 7, 8, 9)[:ndim]
    rng = np.random.default_rng(ndim)
    vol = rng.random(shape)
    M = np.eye(ndim + 1)
    M[:ndim, :ndim] += 0.05 * rng.standard_normal((ndim, ndim))
    M[:ndim, ndim] = 0.3
    got = ndi.map_coordinates(vol, warp_coords_ij(ProjectiveTransform(matrix=M), shape),
                              order=1)
    rows.append({"dimensions": ndim,
                 "max |difference|": np.abs(got - ndi.affine_transform(vol, M, order=1)).max()})
display(pd.DataFrame(rows))
```

N-D warping is therefore a *result* of the coordinate port, not a
complication for it.

### 11.4 Options for the input kinds

**Option A — one `warp`, dispatch on type, not on shape. Recommended.**

    warp(image, inverse_map, *, channel_axis=None, ...)

`inverse_map` is a transform object **or** a coordinate array. Those differ by
type, so no shape is ever sniffed. A bare matrix is refused, with a message
naming the fix; `ProjectiveTransform(matrix=M)` already accepts any
dimensionality, so `(4, 4)` and larger work through it. Callables move to
`warp_coords`, which returns a coordinate array to give back to `warp`.

* Gives M2 and M3 of §10.5: bare matrices and callables both fail loudly.
* Leaves the coordinate-array users alone. The flip does not affect them
  (§10.2), and breaking them buys nothing.
* A positional array that is square with shape $(S + 1, S + 1)$ gets the
  specific "this looks like a homogeneous matrix" error, not a generic one.
* Costs: matrix users add one wrapper call, and callable users lose
  `map_args` and use `functools.partial` instead.

**Option B — the proposed split: `warp` for objects and matrices,
`warp_coordinates` for arrays and callables.**

* Symmetric, and it follows `scipy.ndimage`.
* Makes callables loud.
* But it keeps accepting bare matrices, so the repositories that pass one
  keep flipping silently. M2 is given up.
* It breaks the coordinate-array users for a reason unrelated to
  coordinates.
* `warp_coordinates` is one character from the existing `warp_coords`, which
  takes a callable and returns coordinates. With this option, merge or rename
  the two.

**Option C — copy `scipy.ndimage` fully: three entry points for matrix,
coordinate array and callable.** Conceptually cleanest, most churn, and it
mostly re-implements `scipy.ndimage` without adding to it.

If the ergonomics of `(4, 4)` matter, Option A can take an explicit
`warp(image, matrix=M)` keyword. That keeps the convenience and still breaks
the old positional `warp(image, H)` loudly.

### 11.5 Effect on the stages

* Stage 0: add the Option A / B / C choice to the decision list.
* Stage 4.1: add `channel_axis` to `warp`, and replace the `== (3, 3)` test
  with one that compares against $S$. Behaviour-preserving for 2-D.
* Stage 4.2: the three-line array-order `warp_coords` above replaces the
  present body. N-D support arrives with the flip rather than after it.
* Stage 4.2: fold M2 and M3 into the chosen option.
* Separate from this plan: file the 3-D silent-zero bug of §11.1.

## 12. `line` and `line_nd` are different algorithms

Decision D1 gives the two functions the same signature, which invites the
assumption that one generalises the other. It does not.

### 12.1 `line`: integer Bresenham

`draw/_draw.pyx::_line`. Integer arithmetic only. It takes the axis with the
larger absolute delta as the driving axis, swapping the roles of the two axes
when the line is steep, and steps one pixel along that axis per iteration. An
integer error term $d = 2\,\Delta r - \Delta c$ decides when the minor axis also
steps: $d$ loses $2\,\Delta c$ on each minor step and gains $2\,\Delta r$ on
each major step. The final point is written as the literal `(r1, c1)`, so both
endpoints are always present and the output holds exactly
$\max(|\Delta r|, |\Delta c|) + 1$ pixels.

### 12.2 `line_nd`: sample, then round each axis

`draw/draw_nd.py`. It computes $n = \lceil \max |q - p| \rceil$, samples the
segment at that many equally spaced parameters with `np.linspace`, then rounds
each axis independently. Rounding is `np.round`, which is half to even,
guarded by `_round_safe`. That guard swaps in `np.floor` when the first
coordinate has a fractional part of exactly one half and the step is exactly
1, to stop half to even from opening a two-pixel gap. `endpoint` is False by
default, so the stop point is excluded unless asked for.

The guard tests `coords[0] % 1 == 0.5` and `coords[1] - coords[0] == 1`:

```{code-cell} ipython3
import _skimage2.draw.draw_nd as draw_nd_module

print("\n".join(line_.strip() for line_ in
                inspect.getsource(draw_nd_module._round_safe).splitlines()
                if line_.strip().startswith("if ") and "% 1" in line_))
```

The first test holds at any half — 1.5, 3.5 and −2.5 all fire it, not only
0.5. Both tests must hold, and unit spacing occurs only on the axis with
furthest to travel, so integer endpoints never reach the guard. For integer
input, `line_nd` is `np.round` of its own samples:

```{code-cell} ipython3
pairs_15 = [(p, q) for p, q in box_pairs(15) if p != q]
same_as_round = sum(
    {tuple(s) for s in np.round(line_samples(p, q)).astype(int).tolist()} == sk_line_nd(p, q)
    for p, q in pairs_15)
print(f"integer endpoints in a 15 x 15 box: line_nd equals np.round of its samples "
      f"for {same_as_round} of {len(pairs_15)} pairs")
```

**The guard is direction-sensitive, and this is a live defect.** The spacing
test `coords[1] - coords[0] == 1` is signed. An axis that counts *down*
through the same halves has spacing −1, the test fails, and `np.round` opens
the gap the guard exists to prevent. One segment, named each way round:

```{code-cell} ipython3
def components(points, shape=(6, 6)):
    """Number of 8-connected components of a set of pixels."""
    image = np.zeros(shape, int)
    rr, cc = zip(*points)
    image[list(rr), list(cc)] = 1
    return label(image, connectivity=2).max()


descending = sk_line_nd((3.5, 0), (0.5, 3))
ascending = sk_line_nd((0.5, 3), (3.5, 0))
print("(3.5, 0) to (0.5, 3):", sorted(descending), "components:", components(descending))
print("(0.5, 3) to (3.5, 0):", sorted(ascending), "components:", components(ascending))
```

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.8), layout="constrained")
for ax, (points, title) in zip(axes, [(descending, "from (3.5, 0): row axis counts down"),
                                      (ascending, "from (0.5, 3): row axis counts up")]):
    grid = np.zeros((5, 5))
    for r, c in points:
        grid[r, c] = 1
    ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1.6)
    ax.plot([0, 3], [3.5, 0.5], color=COLOURS["main"], linewidth=1.5)
    ax.set_title(title)
    ax.set_xticks(range(5)), ax.set_yticks(range(5))
```

The line is the true segment; the dark pixels are what `line_nd` draws. Over
random half-integer endpoints in a 20 x 20 box:

```{code-cell} ipython3
rng = np.random.default_rng(0)
counts = {"every axis counts up": [0, 0], "an axis counts down": [0, 0]}
for _ in range(10_000):
    p = rng.integers(0, 20, 2) + 0.5
    q = rng.integers(0, 20, 2) + 0.5
    if np.all(p == q):
        continue
    rr, cc = line_nd(tuple(p), tuple(q), endpoint=True)
    gap = np.abs(np.diff(np.stack([rr, cc], 1), axis=0)).max(1).max() > 1
    key = "every axis counts up" if np.all(q >= p) else "an axis counts down"
    counts[key][0] += gap
    counts[key][1] += 1
for key, (gaps, n) in counts.items():
    print(f"{key}: {gaps} of {n} lines have a gap")
```

The docstring reasons only in the ascending direction, so this reads as an
oversight. It also means that `line_nd` is reversal-symmetric for integer
endpoints only, not in general.

### 12.3 Measured differences

Over every integer endpoint pair in a 13 x 13 box, with `endpoint=True` so
that the point counts match. Translation is by 3 pixels on both axes.

```{code-cell} ipython3
pairs_13 = box_pairs(13)


def most_components(draw):
    """Most 8-connected components in one drawn line, over all pairs."""
    worst = 0
    for p, q in pairs_13:
        points = np.array(sorted(draw(p, q)))
        points -= points.min(0)
        worst = max(worst, components([tuple(x) for x in points.tolist()],
                                      tuple(points.max(0) + 1)))
    return worst


rows = []
for name, draw in (("line", sk_line), ("line_nd", sk_line_nd)):
    rows.append({
        "function": name,
        "pixels for (0,0)-(4,7)": len(draw((0, 0), (4, 7))),
        "most components of one line": most_components(draw),
        "translation failures": sum(
            draw(p, q) != {(r - 3, c - 3) for r, c in draw((p[0] + 3, p[1] + 3),
                                                            (q[0] + 3, q[1] + 3))}
            for p, q in pairs_13),
        "reversal failures": sum(draw(p, q) != draw(q, p) for p, q in pairs_13)})
display(pd.DataFrame(rows))
different = sum(sk_line(p, q) != sk_line_nd(p, q) for p, q in pairs_13)
print(f"line and line_nd differ on {different} of {len(pairs_13)} pairs "
      f"({different / len(pairs_13):.1%})")
```

`line` raises on float input:

```{code-cell} ipython3
print(outcome(lambda: line(0.5, 0, 3, 4)))
```

| | `line` | `line_nd` |
| --- | --- | --- |
| Dimensions | 2 | N |
| Input | integer only; `TypeError` on float | float or integer |
| Stop point | always included | excluded unless `endpoint=True` |
| Point count | $\max\lvert\Delta\rvert + 1$ | $\lceil\max\lvert\Delta\rvert\rceil$, plus 1 with `endpoint` |
| Arithmetic | exact integer error term | float sampling, then per-axis rounding |
| Connectivity | one 8-connected component | one 8-connected component, for integer endpoints |
| Exact half-way tie | always steps early | half to even, so it depends on the parity of the coordinate |

The disagreement is about where the minor axis steps when the true line
passes exactly between two pixels:

```{code-cell} ipython3
print("line(0, 0, 1, 4) rows:              ", line(0, 0, 1, 4)[0].tolist())
print("line_nd((0, 0), (1, 4)) rows:       ", line_nd((0, 0), (1, 4), endpoint=True)[0].tolist())
print("line_nd((1, 0), (2, 4)) rows, minus 1:",
      (line_nd((1, 0), (2, 4), endpoint=True)[0] - 1).tolist())
```

At column 2 the exact row is 0.5. Bresenham's `d >= 0` test steps early.
`np.round` sends 0.5 to 0, so `line_nd` steps late. Move the same line down
one row and `line_nd` steps early, because `np.round` sends 1.5 to 2. That
parity dependence is why `line_nd` is not translation-invariant.

### 12.4 What to do

Neither function generalises the other, and neither dominates: `line` has the
symmetry you want when translating a shape, `line_nd` the symmetry you want
when drawing a path in either direction.

Keep both in this port. Give each a "See Also" that states the difference in
one line, so that the same signatures do not mislead. Merging them is a
separate proposal, and changes the output for the pairs of §12.3 that differ.

Replacing `_round_safe` with a rounding rule that does not depend on parity
is also separate, but it is not only a preference about ties: as §12.2 shows,
the current guard lets `line_nd` return a disconnected line for ordinary
half-integer input. §13.3 carries it as Change 1.

## 13. How our line drawing compares to other libraries

Pillow and OpenCV, at the versions that Setup prints, over all 6561 integer
endpoint pairs in a 9 x 9 box, with `endpoint=True` so the point counts match.

### 13.1 Agreement

```{code-cell} ipython3
pairs_9 = box_pairs(9)
DRAWERS = {"sk.line": sk_line, "sk.line_nd": sk_line_nd, "pillow": pillow_line,
           "opencv 8-conn": lambda p, q: opencv_line(p, q, 8),
           "opencv 4-conn": lambda p, q: opencv_line(p, q, 4)}
drawn = {name: [draw(p, q) for p, q in pairs_9] for name, draw in DRAWERS.items()}
agreement = pd.DataFrame(
    {b: {a: f"{np.mean([x == y for x, y in zip(drawn[a], drawn[b])]):.1%}" for a in drawn}
     for b in drawn})
display(agreement)
either_order = np.mean([drawn["opencv 8-conn"][k] in (sk_line(p, q), sk_line(q, p))
                        for k, (p, q) in enumerate(pairs_9)])
print(f"OpenCV 8-connected equals sk.line in one of the two endpoint orders: {either_order:.1%}")
```

`draw.line` is pixel-identical to Pillow's `ImageDraw.line`; both are textbook
Bresenham. OpenCV's 8-connected line equals our Bresenham in one of the two
endpoint orders for every pair, so it is the same rasteriser with the endpoint
order normalised first. OpenCV's 4-connected line is a different
connectivity, which we do not offer.

### 13.2 Symmetries

```{code-cell} ipython3
display(pd.DataFrame(
    {"reversal symmetric": {n: f"{reversal_rate(d, pairs_9):.1%}" for n, d in DRAWERS.items()},
     "translation invariant": {n: f"{translation_rate(d, pairs_9):.1%}" for n, d in DRAWERS.items()}}))
```

Each of our two functions holds one property and loses the other. OpenCV holds
both. Both properties are attainable together, so neither of our functions is
the best available.

### 13.3 Two changes this suggests

#### Change 1: replace half-to-even rounding in `line_nd`. This is a defect.

`line_nd` rounds with `np.round`, which is half to even, so at an exact
half-way tie the pixel chosen depends on the parity of the absolute
coordinate. Drawing the same shape at row 0 and at row 1 gives different
shapes. No comparator library behaves this way. The `_round_safe` guard
patches one case rather than fixing the rule, and as §12.2 shows it does not
patch that case completely, since it tests a signed $+1$ step and so misses
every descending axis.

Half to even has two separate consequences, and the guard aims at only one.
The first is a **gap**, which the guard catches on an ascending axis and
misses on a descending one. The second is the **parity dependence**, which
produces no gap, so the guard does not see it.

Rounding half up, $\lfloor x + 1/2 \rfloor$, is translation-invariant by
construction: $\lfloor x + t + 1/2 \rfloor = \lfloor x + 1/2 \rfloor + t$ for
integer $t$. It also cannot gap, in either direction. The proof: $\lfloor x +
1/2 \rfloor \le x + 1/2$ and $\lfloor x + 1/2 \rfloor > x - 1/2$ **strictly**,
so the rounding error is in the half-open interval $(-1/2, +1/2]$. Two samples
at most 1 apart therefore round to values strictly less than 2 apart, so at
most 1 apart. `np.round` reaches both ends of the closed $[-1/2, +1/2]$, and
so it can jump 2.

```{code-cell} ipython3
x = np.arange(-400, 401) / 8                  # includes every half
half_up_error = np.floor(x + 0.5) - x
round_error = np.round(x) - x
print("half up: error in", (half_up_error.min(), half_up_error.max()),
      "| np.round: error in", (round_error.min(), round_error.max()))
changed = np.mean([line_nd_half_up(p, q) != sk_line_nd(p, q) for p, q in pairs_9])
print(f"half up: reversal {reversal_rate(line_nd_half_up, pairs_9):.1%}, "
      f"translation {translation_rate(line_nd_half_up, pairs_9):.1%}, "
      f"changes {changed:.1%} of pairs")
```

The minimum error of half up is above $-1/2$ on this grid, because the grid
includes no value where it would reach it; the proof covers the rest. Half up
gives full marks on both symmetries and removes the need for `_round_safe`:
the condition that the guard checks can no longer arise.

A one-word repair to the guard, `abs(coords[1] - coords[0]) == 1`, would close
the descending hole on its own. It would leave the exact float equality tests,
the assumption that only the first coordinate needs inspection, and the parity
dependence in place. Change 1 retires all four together, so prefer it; keep
the repair in reserve as a backport for the 0.x line if the rounding change is
judged too large there.

#### Change 2: normalise the endpoint order in `line`

```{code-cell} ipython3
changed = np.mean([sk_line_sorted(p, q) != sk_line(p, q) for p, q in pairs_9])
opencv_differs = np.mean([sk_line_sorted(p, q) != d for (p, q), d in
                          zip(pairs_9, drawn["opencv 8-conn"])])
print(f"sorted endpoints: reversal {reversal_rate(sk_line_sorted, pairs_9):.1%}, "
      f"translation {translation_rate(sk_line_sorted, pairs_9):.1%}, "
      f"changes {changed:.1%} of pairs; differs from OpenCV on {opencv_differs:.1%}")
```

Sorting the two endpoints before rasterising gives full marks on both
symmetries, as OpenCV does.

The case is weaker than for Change 1: the current behaviour is textbook
Bresenham and matches Pillow exactly, so it is defensible. Against that, a
drawing function whose output depends on which end you named first is
surprising, the fix is one line, and skimage2 is the place to take it. Any
rule that depends only on the unordered pair works; OpenCV's own choice differs
from `sorted()`, as the cell shows, and matching OpenCV bit for bit is not a
requirement.

`line_aa` should get the same treatment as `line`, for consistency. Not
measured here.

### 13.4 What not to do

Do not try to make `line` and `line_nd` produce the same pixels. With both
changes applied they still disagree on some pairs:

```{code-cell} ipython3
both = np.mean([sk_line_sorted(p, q) == line_nd_half_up(p, q) for p, q in pairs_9])
print(f"sorted line and half-up line_nd agree on {both:.1%} of pairs")
```

The residual is inherent: an exact integer error term and a sampled-then-
rounded line choose different pixels at ties. They are different algorithms
with different guarantees, and §12.4 recommends keeping both.

### 13.5 Staging

Both changes alter results, so by rule 4 of §6 they are Group B and must not
ride along with the tuple-signature work of Stage 1.1. They are Stage 3.8 and
3.9. Each needs a migration guide entry with a worked example, because a user
who compares old and new output sees some of their lines move by one pixel.

A separate proposal, out of scope here: OpenCV offers a 4-connected line and we
offer none. A `connectivity` argument on `line` and `line_nd` would close that
gap.

### 13.6 Limits of this comparison

Integer endpoints only, lines no longer than about 12 pixels, in a single 9 x 9
box of start points, so translation invariance is tested against one shift of
three pixels rather than exhaustively. Anti-aliased variants (`line_aa`,
OpenCV `LINE_AA`, Pillow's) are not compared.

## 14. Shimming `order='xy'` for `structure_tensor` and `hessian_matrix`

For a 2-D image, `order='xy'` reverses the axis order before the element list
is built, so the result is the reverse of the `order='rc'` result — in exact
arithmetic. In floating point the two functions behave differently, and on
released code only one of them can be shimmed by reversing the list.

The `hessian-refactor` branch replaces `_hessian_matrix_with_gaussian` with
moment-corrected kernels applied in one pass per axis. Each subsection
measures the released code, then the branch.

```{code-cell} ipython3
def reversal_shim(func, image, sigma, mode="constant", **kwargs):
    """SK1 'xy' as the reversed 'rc' list."""
    return func(image, sigma=sigma, mode=mode, order="rc", **kwargs)[::-1]


def transposed_shim(func, image, sigma, mode="constant", **kwargs):
    """SK1 'xy' as the 'rc' result on the transposed image, transposed back."""
    sigma = sigma if np.isscalar(sigma) else tuple(sigma)[::-1]
    return [h.T for h in func(image.T, sigma=sigma, mode=mode, order="rc", **kwargs)]


def sk1_xy(func, image, sigma, mode="constant", **kwargs):
    """Released `order='xy'`."""
    return func(image, sigma=sigma, mode=mode, order="xy", **kwargs)
```

### 14.1 Measured behaviour of a reversal shim

Sixty random asymmetric images, shapes 12 x 12 to 40 x 40, `sigma` in
$[0.3, 3.0]$, comparing released `order='xy'` against `order='rc'` reversed:

```{code-cell} ipython3
FUNCTIONS = {
    "structure_tensor": (structure_tensor, {}),
    "hessian_matrix, use_gaussian_derivatives=False": (hessian_matrix,
                                                      {"use_gaussian_derivatives": False}),
    "hessian_matrix, use_gaussian_derivatives=True": (hessian_matrix,
                                                     {"use_gaussian_derivatives": True}),
}
rng = np.random.default_rng(0)
cases = [(rng.random(tuple(rng.integers(12, 41, 2))), rng.uniform(0.3, 3.0))
         for _ in range(60)]
rows = []
for name, (func, kwargs) in FUNCTIONS.items():
    worst = [max(np.abs(a - b).max() for a, b in
                 zip(sk1_xy(func, im, s, **kwargs), reversal_shim(func, im, s, **kwargs)))
             for im, s in cases]
    rows.append({"function": name, "images that differ": f"{np.sum(np.array(worst) > 0)} / 60",
                 "worst absolute difference": f"{max(worst):.1e}"})
display(pd.DataFrame(rows))
```

`structure_tensor` is exact, and provably so: the only element that could
differ is the mixed one, `gaussian(d1 * d0)` against `gaussian(d0 * d1)`, and
IEEE multiplication is commutative, so `gaussian` receives bit-identical
input.

The `np.gradient` path differs only by rounding. `np.gradient` along axis 0
then axis 1 computes `((a - b) - (c - d)) / 4` where the other order computes
`((a - c) - (b - d)) / 4`; equal in exact arithmetic, one ulp apart in floating
point.

The Gaussian-derivative path differs in kind.

**On `hessian-refactor`.** The branch's `hessian_matrix` implements
`order='xy'` as the reversed list:

```{code-cell} ipython3
print([line_.strip() for line_ in BRANCH_CORNER.splitlines()
       if "order == 'xy'" in line_ and "return" in line_])
```

So the question on the branch is whether the reversed list equals the Hessian
of the transposed image. Over `coins` and a random 60 x 70 image, the five
modes, and `sigma` 1, 3 and (1, 2.5):

```{code-cell} ipython3
MODES = ["constant", "reflect", "nearest", "wrap", "mirror"]
SIGMAS = [1.0, 3.0, (1.0, 2.5)]
FIXTURES = {"coins": img_as_float(data.coins()),
            "random 60 x 70": np.random.default_rng(7).random((60, 70))}
worst = 0
for image in FIXTURES.values():
    for mode in MODES:
        for sigma in SIGMAS:
            sigma_t = sigma if np.isscalar(sigma) else sigma[::-1]
            reversed_ = branch_hessian(image, sigma, mode)[::-1]
            transposed = [h.T for h in branch_hessian(image.T, sigma_t, mode)]
            worst = max(worst, max(error_of_max(a, b) for a, b in zip(reversed_, transposed)))
print(f"branch: reversed list vs transposed computation, worst over elements, as a "
      f"fraction of each element's largest |value|: {worst:.1e}")
```

### 14.2 A bug, not rounding

Released `_hessian_matrix_with_gaussian` builds the mixed element by two
successive `ndi.gaussian_filter` calls. The cause of the disagreement is
**not** that a 2-D Gaussian is two 1-D passes. One `gaussian_filter1d` pass is
bit-identical to padding once and cropping; so are two passes on different
axes. A second pass on an axis already filtered is not:

```{code-cell} ipython3
image = np.random.default_rng(1).random((50, 60))
PAD = 20


def against_pad_once(filter_func):
    """Max |filter on the image - filter on the edge-padded image, cropped|."""
    padded = np.pad(image, PAD, mode="edge")
    return np.abs(filter_func(image) - filter_func(padded)[PAD:-PAD, PAD:-PAD]).max()


def d1(x, axis):
    """First Gaussian derivative along `axis`, sigma 1, mode 'nearest'."""
    return ndi.gaussian_filter1d(x, 1.0, axis=axis, order=1, mode="nearest")


display(pd.DataFrame({"composition": [
    "one pass on axis 0", "axis 0, then axis 1", "axis 0, axis 1, axis 0", "axis 1 twice"],
    "max error against pad-once": [f"{against_pad_once(f):.1e}" for f in (
        lambda x: d1(x, 0), lambda x: d1(d1(x, 0), 1),
        lambda x: d1(d1(d1(x, 0), 1), 0), lambda x: d1(d1(x, 1), 1))]}))
```

The rule is that **a boundary extension along one axis commutes exactly with
filtering along a different axis, but not with filtering along the same
axis.** A single `gaussian_filter` call touches each axis once, so it is exact.
Released `_hessian_matrix_with_gaussian` composes two calls, so every axis is
filtered twice, and the second call extends again an array that the first has
already smoothed along that axis.

`mode` says how to continue the **image**. Applying the same rule to a
smoothed, differentiated intermediate does not give that intermediate's true
continuation, and differentiating along axis 0 then axis 1 extends a different
array from the reverse order. So the two do not agree at the border. The
mixed element, `order='xy'` against `order='rc'` reversed, on the same random
image:

```{code-cell} ipython3
rows = []
for sigma in (0.3, 0.5, 1.0, 1.5, 3.0):
    xy = sk1_xy(hessian_matrix, image, sigma, use_gaussian_derivatives=True)[1]
    rc = reversal_shim(hessian_matrix, image, sigma, use_gaussian_derivatives=True)[1]
    reach = int(4 * sigma) + 2  # scipy's Gaussian kernels reach 4 sigma
    inner = (slice(reach, -reach),) * 2
    rows.append({"sigma": sigma, "max absolute": f"{np.abs(xy - rc).max():.1e}",
                 "as a fraction of max |Hrc|": f"{error_of_max(xy, rc):.1e}",
                 "max absolute, interior": f"{np.abs(xy[inner] - rc[inner]).max():.1e}"})
display(pd.DataFrame(rows))
```

The interior is the set of pixels more than one kernel radius, $4\sigma$, from
the edge; there the difference is at rounding level. The disagreement is a
boundary effect, it reaches more than half of the element's largest value, and
so **released `hessian_matrix` returns a different mixed
second partial depending on which `order` you ask for**. That is a defect in
released scikit-image, independent of this port. File it.

```{code-cell} ipython3
sigma = 1.5
released = np.abs(sk1_xy(hessian_matrix, image, sigma, use_gaussian_derivatives=True)[1]
                  - reversal_shim(hessian_matrix, image, sigma,
                                  use_gaussian_derivatives=True)[1])
branch = np.abs(branch_hessian(image.T, sigma)[1].T - branch_hessian(image, sigma)[1])
fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
top = released.max()
for ax, (diff, title) in zip(axes, [(released, "released: |xy - rc reversed|, Hrc"),
                                    (branch, "hessian-refactor: same comparison")]):
    shown = ax.imshow(diff, cmap="Blues", vmin=0, vmax=top)
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(shown, ax=axes, shrink=0.8, label="absolute difference")
```

On the released code the difference fills a band along every edge, and is at
rounding level inside. On the branch it is at rounding level everywhere, on the
same colour scale.

Removing `order=` makes the inconsistency unreachable. On released code it
does not remove the border error itself.

#### A fix for the mixed element, on released code

The mixed element can be computed in a single call, with the full `sigma` and
`order=[1, 1]`, which touches each axis once and so is exact against padding
once. The code comment that justifies the two-pass scheme concerns scipy's
**second**-order Gaussian derivatives, which are the diagonal elements. The
mixed element uses only a first derivative along each axis, so a single call
does not bring that problem back:

```{code-cell} ipython3
def one_call_mixed(x, sigma=1.0):
    """Mixed element in one gaussian_filter call, order [1, 1], mode 'nearest'."""
    return ndi.gaussian_filter(x, sigma, order=[1, 1], mode="nearest")


def released_mixed(x, sigma=1.0):
    """Released Hrc, mode 'nearest'."""
    return hessian_matrix(x, sigma=sigma, mode="nearest", use_gaussian_derivatives=True)[1]


display(pd.DataFrame({"mixed element": ["two composed calls (released)", "one call, order=[1, 1]"],
                      "max error against pad-once": [f"{against_pad_once(f):.1e}"
                                                     for f in (released_mixed, one_call_mixed)]}))
```

The diagonals still need two passes along one axis in the released scheme and
keep a border deviation, but they have no ordering ambiguity, so they do not
break the invariant.

#### Fixed on `hessian-refactor`

The branch does not take the `order=[1, 1]` route. It builds every element,
the diagonals included, from one `correlate1d` pass per axis, with a sampled
Gaussian-derivative kernel whose discrete moments are corrected. The kernel's
derivative order on each axis is the number of times that axis is in the
pair. No axis is filtered twice, so by the rule above the border is exact.
Against padding once and cropping, every element, every mode:

```{code-cell} ipython3
NUMPY_PAD = {"constant": "constant", "reflect": "symmetric", "nearest": "edge",
             "wrap": "wrap", "mirror": "reflect"}
rows = []
for mode in MODES:
    worst = [0.0, 0.0, 0.0]
    for fixture in FIXTURES.values():
        for sigma in SIGMAS:
            got = branch_hessian(fixture, sigma, mode)
            ref = branch_hessian(np.pad(fixture, 40, mode=NUMPY_PAD[mode]), sigma, mode)
            for k in range(3):
                worst[k] = max(worst[k], np.abs(got[k] - ref[k][40:-40, 40:-40]).max())
    rows.append({"mode": mode, "Hrr": worst[0], "Hrc": worst[1], "Hcc": worst[2]})
display(pd.DataFrame(rows))
```

The result is bit-identical in every mode, for every element. The values also
change away from the border, because the kernels change: the branch's own
tests measure that change against an exact Gaussian-sum standard
(`tests/skimage2/feature/test_hessian_metrics.py`). File the released defect
anyway, and point the issue at the branch.

### 14.3 The shims

`structure_tensor` — reverse the list. Exact on released code (§14.1).

```python
def structure_tensor(image, sigma=1, mode='constant', cval=0, order='rc'):
    _check_order(order, np.asarray(image).ndim)   # shim owns the guards now
    elems = ski2_structure_tensor(image, sigma=sigma, mode=mode, cval=cval)
    return elems[::-1] if order == 'xy' else elems
```

`hessian_matrix`, on released code — run the whole computation in the
transposed frame, so that padding happens in the same frame as before, then
transpose back.

```python
def hessian_matrix(image, sigma=1, mode='constant', cval=0, order='rc',
                   use_gaussian_derivatives=None):
    image = np.asarray(image)
    _check_order(order, image.ndim)
    if order == 'rc':
        return ski2_hessian_matrix(image, sigma=sigma, mode=mode, cval=cval,
                                   use_gaussian_derivatives=use_gaussian_derivatives)
    # A sequence sigma is per axis, so it reverses with the axes.
    if not np.isscalar(sigma):
        sigma = tuple(sigma)[::-1]
    elems = ski2_hessian_matrix(image.T, sigma=sigma, mode=mode, cval=cval,
                                use_gaussian_derivatives=use_gaussian_derivatives)
    return [h.T for h in elems]
```

`on_hessian.md` section 12 carries this shim as running code.
`error_hessian_structure_tensor.Rmd` reaches the same wrapper from a Gemini
analysis rather than from the border argument above, so the two are
independent. On `coins`, against released `order='xy'`, as a fraction of each
element's largest absolute value, worst over the three elements:

```{code-cell} ipython3
coins = FIXTURES["coins"]
rows = []
for name, (func, kwargs) in FUNCTIONS.items():
    for mode in MODES:
        for sigma in (3.0, (3.0, 4.0)):
            want = sk1_xy(func, coins, sigma, mode, **kwargs)
            got = transposed_shim(func, coins, sigma, mode, **kwargs)
            rows.append({"function": name, "mode": mode, "sigma": str(sigma),
                         "transposed shim": max(error_of_max(g, w) for g, w in zip(got, want))})
table = pd.DataFrame(rows)
display(table.groupby("function")["transposed shim"].max().map("{:.1e}".format))
```

The reversal shim fails in one place, which the aggregate hides. It
reproduces the two diagonals **exactly** — reversing the list swaps `Hrr` and
`Hcc` — and all of the error lands on the mixed element. Per element, with
`mode='constant'`, as a fraction of each element's largest absolute value:

```{code-cell} ipython3
rows = []
for sigma in (1.0, 3.0, (3.0, 4.0)):
    want = sk1_xy(hessian_matrix, coins, sigma, use_gaussian_derivatives=True)
    got = reversal_shim(hessian_matrix, coins, sigma, use_gaussian_derivatives=True)
    overall = max(np.abs(w).max() for w in want)
    rows.append({"sigma": str(sigma),
                 **{lab: f"{error_of_max(g, w):.1%}" for lab, g, w in zip(("Hxx", "Hxy", "Hyy"), got, want)},
                 "Hxy, of the largest |value| of any element":
                     f"{np.abs(got[1] - want[1]).max() / overall:.1%}"})
display(pd.DataFrame(rows))
```

Against the largest value of any element, which the diagonals dominate, the
same error reads smaller. That is the wrong denominator for deciding whether a
shim is usable.

For `use_gaussian_derivatives=False` the reversal is within rounding on every
element (§14.1), because the `np.gradient` path applies no per-call boundary
extension and so is already transpose-equivariant. That is the whole
difference between the two shims: only the two-call Gaussian path needs the
transpose, and within it only the mixed element.

**On `hessian-refactor`, use the reversal shim for both functions.** The
branch's own `hessian_matrix` implements `order='xy'` as the reversed list,
and §14.1 shows that the reversed list equals the Hessian of the transposed
image to rounding, in all five modes and with anisotropic `sigma`. The rest of
this subsection records the released behaviour, and stays relevant only if
Stage 2.1 lands before `hessian-refactor`.

**A decision this forces, on released code.** The transposed shim gives the
*correct* mixed partial, which is not what released SK1 returns at the
border. Either accept that SK1 output changes there and call it a bug fix in
the release notes, or keep a private xy path inside `_skimage2` to reproduce
the old numbers, as §5.3 does for `warp`. Recommendation: take the bug fix and
say so; the old values are wrong at the border by more than half of the
element's largest value (§14.2).

The `hessian-refactor` branch takes that decision. SK1's `hessian_matrix` is
the `_skimage2` function, re-exported, so the branch changes SK1 output with
`use_gaussian_derivatives=True` at every pixel, not only at the border. The
release note for that branch covers this one too.

```{code-cell} ipython3
import _skimage2.feature.corner as ski2_corner

print("skimage.feature.hessian_matrix runs the _skimage2 code:",
      ski.feature.hessian_matrix.__code__ is ski2_corner.hessian_matrix.__code__)
```

### 14.4 Tests the shim needs

**The fixture decides everything.** The existing `test_hessian_matrix_order`
cannot detect a wrong shim. It uses a 5 x 5 array with one spike at the
centre, which is symmetric under transposition, at `sigma=0.1`, where
`truncate=100` drives the kernel to underflow. It passes for both
`use_gaussian_derivatives` values whatever the shim does. Every new test uses
a **non-square, asymmetric** image, **`sigma >= 1`**, and looks at the
**border**, not only the interior.

**On released code, two thirds of the obvious test matrix has no
discriminating power.** A suite can look thorough and still pass a wrong
shim:

* **The diagonals cannot catch the wrong *shim*.** Both candidate shims
  reproduce `Hrr` and `Hcc` exactly, so all the error from choosing the
  reversal lands on the **mixed element**. A test that asserts on the maximum
  over all three elements is dominated by two that are exactly right. **Assert
  on the mixed element by name.** The diagonals still catch a different
  failure, an unreversed `sigma` (the table below), so assert on all three,
  but do not let the aggregate stand in for the mixed one.
* **`use_gaussian_derivatives=False` cannot fail either** (§14.1). It is a
  useful negative control and no test of the shim.
* **`structure_tensor` cannot fail**, for the same reason.

So on released code the discriminating power of the suite sits in one cell of
the matrix: `hessian_matrix`, `use_gaussian_derivatives=True`, mixed element,
at the border. Write that test first, and make sure it fails against a
reversal shim before trusting anything else.

```python
@pytest.mark.parametrize("name,image", list(_fixtures()))
@pytest.mark.parametrize("mode", ["constant", "reflect", "nearest", "wrap", "mirror"])
@pytest.mark.parametrize("sigma", [1.0, 3.0, (1.0, 2.5)])
def test_xy_shim_reproduces_sk1(name, image, mode, sigma):
    """The `order='xy'` shim must match SK1 element for element."""
    got = hessian_matrix(image, sigma=sigma, mode=mode, order="xy",
                         use_gaussian_derivatives=True)
    want = _frozen_sk1_xy(name, mode, sigma)      # from the .npz of item 1
    for element_got, element_want in zip(got, want):
        assert_allclose(element_got, element_want, rtol=1e-12)
```

The numbers each candidate shim gives, at `sigma=(1.0, 2.5)`,
`mode='nearest'`, `use_gaussian_derivatives=True`, against released
`order='xy'`, as a fraction of each element's largest absolute value:

```{code-cell} ipython3
def transposed_unreversed(func, image, sigma, mode="constant", **kwargs):
    """The transposed shim with the mistake of not reversing `sigma`."""
    return [h.T for h in func(image.T, sigma=sigma, mode=mode, order="rc", **kwargs)]


rows = []
for shim_name, shim in (("transpose, sigma reversed", transposed_shim),
                        ("reverse the list", reversal_shim),
                        ("transpose, sigma not reversed", transposed_unreversed)):
    for fixture_name, fixture in FIXTURES.items():
        want = sk1_xy(hessian_matrix, fixture, (1.0, 2.5), "nearest",
                      use_gaussian_derivatives=True)
        got = shim(hessian_matrix, fixture, (1.0, 2.5), "nearest",
                   use_gaussian_derivatives=True)
        rows.append({"shim": shim_name, "image": fixture_name,
                     **{lab: f"{error_of_max(g, w):.0%}" if error_of_max(g, w) > 1e-6
                        else f"{error_of_max(g, w):.0e}"
                        for lab, g, w in zip(("Hxx", "Hxy", "Hyy"), got, want)}})
display(pd.DataFrame(rows))
```

Both fixtures are there because the gap between them matters: on a
photograph the reversal shim is wrong by less than on uniform random data. A
fixture with smooth borders flatters a bad shim, so keep both, and set any
threshold against the photograph.

**After `hessian-refactor`, this cell has no teeth either.** The reversal shim
is then right (§14.1), so a guard test that asserts the reversal shim fails —
the obvious companion of the test above — would itself fail. Do not add it
once the branch is merged. The tests that keep their value are the ones the
branch depends on: on a non-square, asymmetric image, at `sigma >= 1`, in
every mode, each element equals padding once and cropping, and the transposed
computation equals the reversed list. Add the 180-degree check of rule 8 of
§6 too. It costs one line, and it catches a shifted kernel, which the
transpose check does not.

The other items the suite needs:

1. **Characterisation.** Before removing `order=`, freeze today's
   `order='xy'` output for a small parameter matrix into an `.npz` under
   `tests/skimage/feature/`. After the change the shim must reproduce it.
   This is the only test that pins "SK1 behaviour preserved", because after
   the removal there is no other source of truth. Compare with
   `assert_allclose(rtol=1e-12)`, never `assert_array_equal`: the
   `np.gradient` path differs by rounding between orders (§14.1) and would
   make exact comparison fragile across platforms. Record the border values
   of the Gaussian path as the *corrected* ones, per the decision in §14.3. If
   `hessian-refactor` merges first, freeze its output instead; the released
   values are then no longer what SK1 returns.
2. **Sequence sigma.** `sigma=(1.0, 2.5)` on a non-square image,
   `order='xy'`. Forgetting to reverse `sigma` inside the transposed shim does
   not raise, and it is not a small drift: the table above shows it on every
   element, the diagonals included, because every axis is then smoothed at
   the other axis's width. So the two failures are distinguishable by the
   assertion that fires.
3. **Boundary modes.** All five of `constant`, `reflect`, `nearest`, `wrap`
   and `mirror`. The defect is a boundary effect, so a suite that exercises
   only the default tests the interior. The transposed shim is exact in all
   five; a shim that special-cases one is wrong.
4. **Guards, now owned by the shim.** `order='xy'` with 3-D input raises
   `ValueError` with the old message; an unrecognised `order` raises
   `ValueError` with the old message. Both functions. `_skimage2` no longer
   raises these.
5. **Structure.** Return type is a `list`; length is $(n^2 + n) / 2$; element
   shapes match the input, so a stray transpose fails loudly on a non-square
   image; `float32` input gives `float32` elements, and the transpose does not
   upcast.
6. **N-D pass-through.** For 3-D and 4-D input, `order='rc'` and the default
   give identical results, element for element.
7. **Warning.** `use_gaussian_derivatives=None` still raises exactly one
   `FutureWarning` with the old message, and its `stacklevel` still points at
   the caller. The shim adds a frame; use the existing
   `_shared/utils.py::_warning_stacklevel` machinery.
8. **Invariance of the consumers.** `structure_tensor_eigenvalues` and
   `hessian_matrix_eigvals` return the same values for `rc` and `xy` element
   order, because reversing the elements conjugates the tensor by a swap and
   eigenvalues do not change under it. A cheap property test.
9. **Internal callers.** `corner_harris`, `corner_shi_tomasi`,
   `corner_foerstner`, `shape_index` and `feature/censure.py` all pass
   `order='rc'` today. Dropping the argument at those call sites is
   mechanical; their existing tests are the net. Confirm they are untouched.

## 15. The 3-D plane survey

The review's longest section walks the code base for functions that accept
3-D input and might treat one axis as the "plane". It is a survey with a plan
per routine, and it is the part of the review that this plan can most easily
lose, because most entries look like docstring work and a few are not.

**How to read it.** Each entry is one of three kinds.

1. **Pure relabelling** — "replace `(M, N)` with `(I, J)` throughout". These
   are Group A item A4, already in §3. No decision needed.
2. **A semantic axis to expose** — the function does treat one axis
   specially, so it needs `channel_axis=` or `plane_axis=` and a docstring
   saying so. Group A while the default preserves behaviour, Group B
   otherwise.
3. **A convention inside the arithmetic** — rarer, and the only kind that can
   change numbers silently.

Apply the checks of rules 7 and 8 of §6 to sort kind 2 from kind 3. They
answer the question that the survey asks, by measurement.

**Entries with a plan of their own**, beyond the relabelling sweep:

`draw/draw3d.py::ellipsoid`; `draw/draw.py::rectangle`, `set_color`;
`filters/rank/*::_core_3D` and the percentile variants
(`autolevel_percentile`, `gradient_percentile`, `mean_percentile`);
`filters/lpi_filter.py`; `filters/ridges.py`; `feature/_hog.py::hog`;
`feature/peak.py::_prominent_peaks`; `feature/template.py::match_template`;
`graph/_rag.py::rag_mean_color`, `show_rag`; `io/_io.py::imsave`;
`measure/_ccomp.pyx`; `measure/_marching_cubes_lewiner.py::marching_cubes`;
`measure/_regionprops.py::regionprops` and `regionprops_table`;
`measure/_regionprops_utils.py::euler_number`;
`measure/profile.py::profile_line`; `morphology/_skeletonize.py::skeletonize`;
`registration/_optical_flow.py::optical_flow_tvl1`, `optical_flow_ilk`;
`restoration/deconvolution.py::richardson_lucy`;
`restoration/_denoise.py::denoise_bilateral`, `denoise_wavelet`;
`restoration/non_local_means.py::denoise_nl_means`;
`segmentation/boundaries.py::mark_boundaries`;
`segmentation/random_walker_segmentation.py::random_walker`;
`segmentation/_watershed.py::watershed`;
`segmentation/slic_superpixels.py::slic`;
`segmentation/active_contour_model.py::active_contour`;
`segmentation/_quickshift.py::quickshift`;
`segmentation/_felzenszalb.py::felzenszalb`; `util/unique.py::unique_rows`.

That is about thirty routines. They do not form a stage: each belongs to the
group its own plan puts it in, and several are already in §3 under A5. What
they need from this plan is a tracker, so that the sweep of Stage 1.6 does not
absorb the ones that are not sweeps.

**Handling.** Before Stage 1.6 begins, run the checks of rules 7 and 8 over the
thirty and record the result for each in a table in this document. That turns
the survey from prose into a checklist, and it prevents the one outcome that
matters: a function of kind 3 going through a docstring-only pull request with
its arithmetic untouched and its convention still wrong. This notebook does
not run that survey yet.

(sec-surf)=
## 16. Offsets that the transpose check cannot see: the SURF determinant

`hessian_matrix_det(approximate=True)` and `blob_doh` compute the SURF
determinant of the Hessian with box filters on an integral image
(`feature/_hessian_det_appx_pythran.py`). `skimage-workbooks`
`on_hessian_det_approx.md` measures the defects of the released code. One of
them is a coordinate defect, and it is the reason for rule 8 of §6.

### 16.1 The defect

The released box sum `_integ` reads the integral image at the rectangle's
first row and column, where it should read one before them. So every box is
one pixel down and to the right of where the code says, and every output is
one pixel up and to the left of its cause. On two disks centred at (60, 80)
and (140, 190):

```{code-cell} ipython3
disks = np.zeros((200, 260))
for centre, radius in (((60, 80), 12), ((140, 190), 20)):
    disks[disk(centre, radius)] = 1
print("released blob_doh centres:",
      sorted(blob_doh(disks, threshold=0.005)[:, :2].tolist()))
```

### 16.2 Why rule 7 misses it

The shift is the same on both axes, so transposing the image leaves it
unchanged. `surf-fixes` ports the box filters from dlib (§16.3). First, the
fetched port against `surf_det`, which computes the same filters by
correlation, on signed noise:

```{code-cell} ipython3
noise = np.random.default_rng(0).normal(size=(30, 34))
print("port vs surf_det, worst over sigma 0.5, 3, 4.2, 9, as a fraction of max |value|:",
      f"{max(error_of_max(SURF_PORT['_hessian_matrix_det'](integral_image(noise), s), surf_det(noise, s)) for s in (0.5, 3, 4.2, 9)):.1e}")
```

Then the two checks, on the released code and on the port, over `coins` and a
random 60 x 70 image. Each value is the worst difference, as a fraction of the
largest absolute output:

```{code-cell} ipython3
rows = []
for sigma in (1, 2.5, 3, 4.2, 9):
    row = {"sigma": sigma}
    for name, func in (("released", lambda im: hessian_matrix_det(im, sigma=sigma)),
                       ("surf-fixes", lambda im: surf_det(im, sigma))):
        row[f"{name}, transpose"] = max(transpose_error(func, f) for f in FIXTURES.values())
        row[f"{name}, half turn"] = max(half_turn_error(func, f) for f in FIXTURES.values())
    rows.append(row)
display(pd.DataFrame(rows).set_index("sigma").map("{:.1e}".format))
```

`blob_doh` on the transposed image gives the transposed centres, wrong or
right, so it also passes rule 7. With the port in place of the released
determinant, the centres are the true ones:

```{code-cell} ipython3
def from_integral(integral, sigma):
    """`surf_det` on the image that `integral` integrates."""
    image = np.diff(np.diff(np.pad(integral, ((1, 0), (1, 0))), axis=0), axis=1)
    return surf_det(image, sigma)


released_det_func = blob_module._hessian_matrix_det
for name, det_func in (("released", released_det_func), ("surf-fixes", from_integral)):
    blob_module._hessian_matrix_det = det_func
    try:
        centres = sorted(blob_doh(disks, threshold=0.005)[:, :2].tolist())
        transposed = sorted(blob_doh(disks.T, threshold=0.005)[:, 1::-1].tolist())
    finally:
        blob_module._hessian_matrix_det = released_det_func
    print(f"{name}: centres {centres}; from the transposed image {transposed}")
```

A function can be wrong about where its output belongs and still pass every
transpose test.

### 16.3 The fix

On the `surf-fixes` branch, which builds on `hessian-refactor`:

* the box filters are centred on the output pixel, so the shift goes;
* boxes that reach outside the image count those pixels as zero, so the
  border does not depend on a corner rule;
* `blob_doh` computes one scale plane per distinct filter size, and reports
  that size as `sigma`.

The code is a port of dlib's `hessian_pyramid`, under the Boost Software
License; `LICENSE.txt` names it. The released code is a close translation of
GPL-licensed OpenSURF, which is a separate question for the maintainers
(`skimage-workbooks` `on_hessian_det_approx.md` §9.3 and
`on_surf_dlib_port.md`).

### 16.4 What it means for this plan

It is not a Group B item: nothing in it reverses `x` and `y`, and `blob_doh`
already returns `(row, col, sigma)`. It does change the numbers that
`blob_doh` returns, by one pixel and in its `sigma` values, so its release
note belongs beside the Group B notes. It also shows that the coordinate audit
needs rule 8 as well as rule 7: an offset along the diagonal is a coordinate
error that transposition cannot find.

## 17. Summary

| claim | measured result | section |
| --- | --- | --- |
| The reversal is in `warp_coords`, `_warp_fast`, `matrix_transform`, `swirl`, `rotate` | found at the lines of the pinned commit | §2 |
| The gallery is SK1-only | no `skimage2` import in `doc/examples` | §2 |
| $P R(\theta) P = R(-\theta)$ | exact to rounding over a full turn | §4 D2 |
| `rotate(+θ)` equals the array-order rotation by −θ | yes | §10.1 |
| `swirl` already takes radians | 2π is a no-op; 360 is not | §4 D6 |
| Most gallery `warp` calls pass a transform object | 18 of 20 executed calls | §10.2 |
| 3-D `warp` with a transform object fails silently | all-zero output at `order=1` | §11.1 |
| The array-order `warp_coords` is N-D | equals `affine_transform` in 2-D, 3-D, 4-D | §11.3 |
| `line_nd` gaps on a descending axis | 5100 of 7271 random half-integer lines with a descending axis; 0 of 2707 ascending | §12.2 |
| Half-up rounding and sorted endpoints give both symmetries | full marks on both | §13.3 |
| Released `hessian_matrix` mixed element depends on `order` | at the border, more than half its largest value | §14.2 |
| On `hessian-refactor` the reversal shim is exact | to rounding; pad-once is bit-identical | §14.1, §14.2 |
| Released SURF determinant is shifted by (1, 1) | passes rule 7, fails rule 8; `blob_doh` centres off by one | §16 |

### Limits

* Measurements are on scikit-image `main` at commit `c8a5265`, which Setup
  checks, and on the branch files at commit `dffbec9`, fetched by hash. Line
  numbers belong to those commits.
* The GitHub searches of D4, D6, §3 item 25 and §10.2 to §10.7 are records of
  past searches, with their dates and methods. They do not run here, and
  their counts can change.
* The 3-D plane survey of §15 has not run.
* Random corpora use fixed seeds. The counts in §12.2 and §14.1 depend on the
  corpus; the conclusions do not depend on the seed, but the exact numbers do.
* Pillow and OpenCV are at the versions that Setup prints. §13 compares
  integer endpoints in a 9 x 9 box only, and does not compare anti-aliased
  lines.
* The branch Hessian and the SURF port run here as plain Python from the
  fetched files, not as the compiled scikit-image build of the branch.
