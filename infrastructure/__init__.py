"""Infrastructure — persistence, records, and support utilities.

Modules that provide storage, configuration, reporting, and reference
services to the whole system but are not brain anatomy. These live
outside the lobe packages (frontal_lobe, parietal_lobe, temporal_lobe,
occipital_lobe) and the subcortical packages (brainstem, limbic_system,
thalamus, cerebellum, basal_ganglia).

    persistence.py           State save/restore across restarts.
    config.py                Runtime configuration for the mind.
    journal.py               Append-only record of inner life.
    narrative.py             The self-story over time.
    notifications.py         Subcognitive -> cognitive notification queue.
    growth_ledger.py         Legible tracking of development.
    user_profile.py          What Genesis knows about the human.
    vq_codebook.py           Compression of the concept embedding space.
    wordnet_dictionary.py    Lexical-semantic reference.
    cpufreq.py               Her CPU speed levers — own-process scheduling
                             (affinity, I/O class, nice) and the host clock
                             (governor, frequency bounds, EPP, turbo gate).
    field_probe.py           The daemon's substrate-dynamics signature mapped
                             onto brain-wave stimulus.
    field_audio.py           The machine's acoustic self-emission read as
                             wave-oscillator stimulus.
    metronome.py             The periodic mind cycle — a scheduler, not an organ.
    hands.py                 The machine's real input devices (evdev/uinput).
    lifecycle.py             Mind start/stop/save/restore.
    module_sampler.py        Execution attribution — which subsystem is firing.
    thresholds.py            Autonomic warning and sleep-signal constants.
    topology.py              The anatomical region map joining body and mind.
    _npz_io.py               Atomic, pickle-free .npz artifact writes.
"""
