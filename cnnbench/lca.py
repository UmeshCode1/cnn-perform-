"""Boundary-preserving energy and life-cycle calculations for paired scenarios."""
from dataclasses import dataclass
from math import ceil, isfinite


def nonnegative(value):
    if not isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative quantity")
    return value


def operational_kg(energy_j, intensity_kg_per_kwh):
    return nonnegative(energy_j) / 3_600_000 * nonnegative(intensity_kg_per_kwh)


def allocated_embodied_kg(inventory_kg, active_hours, service_hours):
    if not isfinite(service_hours) or not 0 <= active_hours <= service_hours or service_hours <= 0:
        raise ValueError("Allocation requires a positive service life and valid active hours")
    return nonnegative(inventory_kg) * active_hours / service_hours


def break_even(base_fixed, base_unit, variant_fixed, variant_unit):
    """Return the first volume after which the variant stays at or below the baseline."""
    extra = nonnegative(variant_fixed) - nonnegative(base_fixed)
    saved = nonnegative(base_unit) - nonnegative(variant_unit)
    if saved < 0 or (saved == 0 and extra > 0):
        return None
    if extra <= 0:
        return 0
    return ceil(extra / saved)


@dataclass(frozen=True)
class Scenario:
    name: str
    energy_boundary: str
    preparation_j: float
    inference_j: float
    preparation_intensity: float
    inference_intensity: float
    allocated_embodied: float

    def totals(self, inferences):
        if type(inferences) is not int or inferences < 0:
            raise ValueError("Expected a nonnegative integer inference volume")
        return {
            "energy_boundary": self.energy_boundary,
            "energy_j": nonnegative(self.preparation_j) + inferences * nonnegative(self.inference_j),
            "operational_kg_co2e": self.fixed_operational() + inferences * self.unit_operational(),
            "embodied_kg_co2e": nonnegative(self.allocated_embodied),
            "life_cycle_kg_co2e": self.fixed_carbon() + inferences * self.unit_operational(),
        }

    def fixed_operational(self):
        return operational_kg(self.preparation_j, self.preparation_intensity)

    def unit_operational(self):
        return operational_kg(self.inference_j, self.inference_intensity)

    def fixed_carbon(self):
        return self.fixed_operational() + nonnegative(self.allocated_embodied)

    def compare(self, variant):
        if self.energy_boundary != variant.energy_boundary:
            raise ValueError("Match energy boundaries before comparison")
        return {
            "energy_break_even_inferences": break_even(
                self.preparation_j, self.inference_j, variant.preparation_j, variant.inference_j),
            "carbon_break_even_inferences": break_even(
                self.fixed_carbon(), self.unit_operational(),
                variant.fixed_carbon(), variant.unit_operational()),
        }
