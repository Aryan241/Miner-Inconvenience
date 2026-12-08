"""
Provenance tracking: what a measurement is allowed to claim.

A DGMS verdict is only as trustworthy as the two things underneath it:

  1. Is the model's SCALE surveyed, or assumed? Structure-from-motion without
     GCPs or RTK/PPK recovers geometry only up to an unknown scale factor. Any
     check on an absolute LENGTH (width, berm height, sight distance, ponding
     depth, volume) is then unverifiable. Checks on a RATIO or an ANGLE
     (gradient, bench face angle) survive, because a uniform scaling leaves
     them unchanged.

  2. Are the FLEET dimensions confirmed? Three of the four haul-road rules are
     parameterised on the client's largest vehicle. `3 × width + 5` with a
     guessed 5.5 m dumper gives a 21.5 m threshold that every road on site is
     then judged against.

When either is missing the honest answer is not FLAGGED and not COMPLIANT.
It is INDETERMINATE, plus a named blocker saying what would resolve it.
Reporting a confident verdict on invented metres is worse than reporting
nothing, because someone will act on it.
"""

import json
import os

# Scale sources that tie the model to the ground with surveyed control.
SURVEYED_SCALE_SOURCES = {"gcp", "rtk", "ppk", "known_baseline"}

# Scale recovered from onboard consumer GPS in image EXIF. Absolute position is
# only good to a few metres, but over a site a few hundred metres across the
# implied SCALE is good to roughly a percent — enough to screen and triage,
# short of what a 21.5 m threshold should be certified against.
APPROXIMATE_SCALE_SOURCES = {"exif_gps", "image_geotags"}

COMPLIANT = "COMPLIANT"
FLAGGED = "FLAGGED"
INDETERMINATE = "INDETERMINATE"

# What each check depends on.
#   "scale" — the measurement is an absolute length or volume
#   "fleet" — the threshold is derived from client vehicle dimensions
CHECK_DEPENDENCIES = {
    "haul_road_width":    {"scale", "fleet"},
    "berm_height_left":   {"scale", "fleet"},
    "berm_height_right":  {"scale", "fleet"},
    "corner_visibility":  {"scale", "fleet"},
    "gradient":           set(),          # rise/run — scale-invariant
    "bench_face_angle":   set(),          # angle — scale-invariant
    "dump_slope_angle":   set(),          # angle — scale-invariant
    "ponding_depth":      {"scale"},
    "ponding_volume":     {"scale"},
    "volume_change":      {"scale"},
}

BLOCKER_TEXT = {
    "scale_not_surveyed": (
        "Model scale is assumed, not surveyed. Absolute lengths are "
        "unverifiable. Resolved by: RTK/PPK flight logs, ground control "
        "points, or one surveyed baseline visible in the imagery."
    ),
    "scale_approximate": (
        "Model scale came from consumer GPS geotags, good to roughly a "
        "percent over a site this size. Usable to screen and prioritise, "
        "not to certify against a metre-level threshold. Resolved by: "
        "RTK/PPK logs or ground control points."
    ),
    "fleet_dimensions_assumed": (
        "Vehicle and tyre dimensions are placeholder values, so the "
        "threshold is a guess. Resolved by: confirmed largest vehicle "
        "width and tyre diameter for the working fleet."
    ),
}


def sidecar_path(dem_path):
    """Provenance sidecar sits next to the DEM: dem.tif -> dem.provenance.json"""
    base, _ = os.path.splitext(dem_path)
    return base + ".provenance.json"


class Provenance:
    """Decides what a given check is entitled to conclude."""

    def __init__(self, dem_path=None, config=None):
        self.dem_path = dem_path
        self.dem_meta = {}

        if dem_path:
            path = sidecar_path(dem_path)
            if os.path.exists(path):
                with open(path) as f:
                    self.dem_meta = json.load(f)

        # Absent a sidecar we must assume the worst: an unlabelled DEM has no
        # evidence that its scale was ever surveyed.
        self.scale_source = self.dem_meta.get("scale_source", "unknown")
        self.scale_surveyed = self.scale_source in SURVEYED_SCALE_SOURCES
        self.scale_approximate = self.scale_source in APPROXIMATE_SCALE_SOURCES

        prov = (config or {}).get("provenance", {})
        self.fleet_confirmed = prov.get("fleet_dimensions") == "confirmed"
        self.fleet_confirmed_by = prov.get("confirmed_by")
        self.fleet_confirmed_on = prov.get("confirmed_on")

    # -- per-check reasoning -------------------------------------------------

    def blockers_for(self, check_name):
        """Named reasons this check cannot reach a verdict. Empty = it can."""
        deps = CHECK_DEPENDENCIES.get(check_name, {"scale", "fleet"})
        blockers = []
        if "scale" in deps and not self.scale_surveyed:
            # Approximate scale is a weaker blocker than no scale at all, and
            # says something different about what it would take to clear it.
            blockers.append("scale_approximate" if self.scale_approximate
                            else "scale_not_surveyed")
        if "fleet" in deps and not self.fleet_confirmed:
            blockers.append("fleet_dimensions_assumed")
        return blockers

    def status_for(self, check_name, compliant):
        """COMPLIANT / FLAGGED where the inputs support a verdict, else INDETERMINATE."""
        if self.blockers_for(check_name):
            return INDETERMINATE
        return COMPLIANT if compliant else FLAGGED

    def annotate(self, record, check_name, compliant):
        """
        Stamp a result record with its status.

        An INDETERMINATE record still carries `provisional_verdict` — the
        answer the rules WOULD give if the blockers were cleared — so the
        measurement is not lost, only correctly labelled as uncertifiable.
        """
        blockers = self.blockers_for(check_name)
        record["status"] = self.status_for(check_name, compliant)
        if blockers:
            record["provisional_verdict"] = COMPLIANT if compliant else FLAGGED
            record["blocked_by"] = blockers
        return record

    # -- reporting -----------------------------------------------------------

    def certifiable_checks(self):
        return sorted(k for k in CHECK_DEPENDENCIES if not self.blockers_for(k))

    def blocked_checks(self):
        return sorted(k for k in CHECK_DEPENDENCIES if self.blockers_for(k))

    def as_dict(self):
        return {
            "scale_source": self.scale_source,
            "scale_surveyed": self.scale_surveyed,
            "scale_approximate": self.scale_approximate,
            "scale_m_per_unit": self.dem_meta.get("scale_m_per_unit"),
            "scale_note": self.dem_meta.get("note"),
            "fleet_dimensions_confirmed": self.fleet_confirmed,
            "fleet_confirmed_by": self.fleet_confirmed_by,
            "fleet_confirmed_on": self.fleet_confirmed_on,
            "certifiable_checks": self.certifiable_checks(),
            "blocked_checks": self.blocked_checks(),
            "blockers": {b: BLOCKER_TEXT[b] for b in sorted(
                {b for k in CHECK_DEPENDENCIES for b in self.blockers_for(k)}
            )},
        }

    def print_banner(self):
        """Make the limits of this run impossible to miss in the console."""
        width = 60
        print("-" * width)
        if self.scale_surveyed and self.fleet_confirmed:
            print("PROVENANCE: all checks certifiable")
            print(f"  scale source          : {self.scale_source}")
            print("  fleet dimensions      : confirmed")
            print("-" * width)
            return

        print("PROVENANCE: THIS RUN CANNOT CERTIFY EVERY CHECK")
        print(f"  scale source          : {self.scale_source}"
              f"{'' if self.scale_surveyed else '  <-- NOT SURVEYED'}")
        print(f"  fleet dimensions      : "
              f"{'confirmed' if self.fleet_confirmed else 'ASSUMED (placeholder values)'}")
        print()
        print(f"  certifiable : {', '.join(self.certifiable_checks()) or '(none)'}")
        print(f"  INDETERMINATE: {', '.join(self.blocked_checks()) or '(none)'}")
        print()
        for b in sorted({b for k in CHECK_DEPENDENCIES for b in self.blockers_for(k)}):
            print(f"  ! {BLOCKER_TEXT[b]}")
        print("-" * width)


def write_sidecar(dem_path, scale_source, **fields):
    """Record how a DEM got its scale, next to the DEM itself."""
    meta = {"scale_source": scale_source}
    meta.update(fields)
    path = sidecar_path(dem_path)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    return path
