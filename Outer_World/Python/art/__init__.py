"""Art — the plastic arts: the canvas and the studio tools.

Rust mirror: ``Outer_World.Rust.src.art`` holds the structural and
mathematical body (raster surfaces, stroke geometry, color math);
this package holds the written description of what she makes and why.
Mirror map — ``Outer_World.Rust.src.art``:
    ``canvas.rs``     ↔ ``canvas.py``      (raster surface, blending)
    ``color.rs``      ↔ ``canvas.py``      (sRGB↔linear, RGB↔HSV, spectra)
    ``geometry.rs``   ↔ ``canvas.py``      (bezier, catmull-rom, arc length)
    — no counterpart: ``studio.py`` (tool wiring only)

"""
