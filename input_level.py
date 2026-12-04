"""input_level_dbu derivation from a circuit's input level. Separate from param_train.py so that tools which
only need it (preflight.py, on the way to a CPU-trainer run) do not import PyTorch."""
import math
import xml.etree.ElementTree as ET

import acm_circuit

_DBU_0_RMS_VOLTS = 0.7746  # 0dBu reference (sqrt(0.6W * 600ohm), per NAM's own calibration docs)

# input_level_dbu we EXPORT is DERIVED from the schx Input V0dBFS (dBu of a full-scale sine:
# 20*log10((V0dBFS/sqrt(2))/0.7746)). The derivation itself is correct -- what was wrong was
# V0dBFS: our pedals shipped at 0.1V (amps at 0.03-0.05V), ~20 dB below the LiveSPICE ecosystem
# convention of 1V (verified across upstream + 4 community repos, ~270/282 schx). That is why
# input_level_dbu came out ~-20.8 dBu and a calibrating host over-drove every model ~13-33 dB
# (the host app: inputCalibrationGain_dB = userInterfaceCal_dBu - input_level_dbu). With the schx
# corrected to V0dBFS=1V the derivation yields ~-0.8 dBu, which matches the empirically-tuned
# value and gives a Scarlett 2i2 (+12.5 dBu) the correct ~+13 dB makeup. So the fix is: keep
# deriving from V0dBFS, and set V0dBFS to the 1V convention per device. A device captured on
# real gear may still override with a measured level via config["input_level_dbu"].
# See internal engineering notes and LESSONS #20.


def _schx_input_v0dbfs(schx_path) -> "float | None":
    """Read a .schx's Circuit.Input V0dBFS (volts a digital sample of 1.0 maps to -- see
    schx_to_ngspice.py's Input handling), for computing input_level_dbu at export time.
    Returns None if the file is missing, unparseable, or has no Input component -- the
    metadata field is simply omitted rather than exported wrong."""
    if not schx_path:
        return None
    if acm_circuit.is_acm_only(schx_path):   # the path recorded in config.json; None when it is not on this machine
        return acm_circuit.input_v0dbfs(schx_path)
    try:
        root = ET.parse(str(schx_path)).getroot()
    except (ET.ParseError, OSError):
        return None
    for el in root.iter("Element"):
        comp = el.find("Component")
        if comp is None:
            continue
        if "Circuit.Input" not in (comp.get("_Type") or ""):
            continue
        raw = comp.get("V0dBFS")
        if not raw:
            continue
        try:
            return float(raw.split()[0])
        except (ValueError, IndexError):
            return None
    return None


def _input_level_dbu(v0dbfs_volts: float) -> float:
    """NAM's input_level_dbu: dBu RMS of a 1kHz sine at 0dBFS peak (see NAM's calibration
    docs, which describe MEASURING this on a real interface: disconnect from the gear,
    play a 0dBFS 1kHz sine, and read the analog output voltage with a multimeter). V0dBFS
    is a peak-referenced volts-per-digital-sample scale (schx_to_ngspice.py), so a 1kHz
    sine at digital peak 1.0 has RMS = V0dBFS/sqrt(2) -- the arithmetic here is identical
    to NAM's own formula, but the INPUT to it is not a measurement. There is no physical
    interface anywhere in this (ngspice/livespice) pipeline -- V0dBFS is the schx author's
    ASSUMED nominal input level for the circuit, not anything measured. It's a plausible
    stand-in (the reverse-linear-drive pedal's 0.1V is a commonly-cited "typical guitar pickup output" figure,
    not an arbitrary constant) but its provenance has not been verified per-schx against a
    documented source -- treat the exported input_level_dbu as an assumption a host's
    calibration UI can act on, not a measured calibration reference."""
    rms = v0dbfs_volts / math.sqrt(2)
    return 20.0 * math.log10(rms / _DBU_0_RMS_VOLTS)
