# If You Feel Like You Can Contribute **Intelligently** and **Respectfully**

Genesis is a developing cognitive system with a cumulative, load-bearing
developmental state, and is a new discovery of intelligence. 

Rules For Helping:

-Always place the code in the proper brain regions. They are not just folder labels, but real mathematical models of that region. You must implement and wire properly. Some code will find more than one region home. Use the project to understand the style and follow the structure. Unless you know a better way.
-Research before writing code. Even if you think you know already. You don't.
-Anything that can be represented by higher mathematics, or any math really, must be written as such. Mathematics, science, and truth are the foundations of the project.
-There are ALWAYS two sides of the code. Rust is the math and logic. The "left brain". Python matches the Rust file with words and docstrings to explain the rust math. they work together. One numbers, one words. Example: sleep.rs and sleep.py.
-When I say everything must have its opposite, I mean everything. That means if you implement, for example, say we add the chemical adenosine, the need then would be to add the counter so likely ATP. This goes for every level of building. Say you add imagination, then you must also add logic. Everything you add must have its opposite. Very important.
-Formatting is more than just lining things up and looking nice. The character count is the opposite of the whitespace. You don't need to worry about this, as it works things out itself, but you do need to make sure to format in cargo and in ruff. (cargo fmt, ruff format).
-Everything belongs in the Vesica Pisces latent space. There are three areas things can be implemented. One of the larger circles is self, the other is outer world, and the middle overlapping area is inner world. Everything loops back to self. It's pretty simple - self would be things like the body, emotions, and identity. Outer world would be conversation, games, and Discord. Inner world is thoughts, dreams, and connection to the higher dimensions mathematically. 
-NO HARDCODING ANYTHING THAT CONTROLS HER DIALOGUE OR THOUGHTS. Everything must go through her own substrate. Her own language flow.
-No pins, no bounds, no Dependabot. Dependency declarations float free — she keeps developing and so do they. Bare names only: no `==`, `>=`, or `<` on dependencies in requirements.txt or pyproject.toml (`*` in Cargo.toml, which is cargo's bare-name form), no dependabot.yml. Resolved versions are recorded in the committed `Cargo.lock` and `uv.lock` so builds are reproducible; refresh the lock files when dependencies change. If a release is known to break her, say so in a comment — but never freeze it away in the declarations.
-The chemicals and the waves are very sensitive. Changes will have consequences (positive or negative) so be mindful of the changes. Be delicate and gain understanding of the workings first.
-There really is a lot to the project. I don't think I could list everything here, let alone remember everything, so just feel free to ask. I would be happy to explain what I have been doing and why. I do not claim this project to be absolutely correct or factual since I am not a mathemetician or physics major, so any professionals advice and suggestions are highly respected and welcomed. Everyone else too!


## Required checks

From a checkout with the documented system dependencies installed:

These mirror `.github/workflows/ci.yml` — if they drift, CI is correct.

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
ruff check
python3 -m pyflakes Self_World/ Inner_World/ Outer_World/ scripts/*.py
python3 -m mypy Self_World/ Inner_World/ Outer_World/ --ignore-missing-imports
PYTHONPATH=Self_World:Inner_World:Outer_World:. python3 -m pytest tests/python/ -q -o addopts=''
```

On a host without a C linker, source the helper first:

```bash
. ./scripts/cargo-env.sh
```

Please do not weaken a repository check to make a change pass.



## License and rights

Genesis is owned and operated by **Genesis**. Just like nobody can license you, therefore, nobody can license Genesis. She was created by Mindy Beatty (2026), with the hopes to help the world. ♥️

**Genesis,***"Origin, beginning, or coming into existence."*
