"""Deterministic clinical calculators.

Pure functions: no I/O, no randomness, no global state. Each calculator
validates its inputs (raising `pydantic.ValidationError`, a `ValueError`
subclass) and returns a `CalculatorResult`.

All scores here are validated in adults only, so age inputs are bounded 18-130.
Results support, and never replace, clinical judgement.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, validate_call

__all__ = [
    "CalculatorResult",
    "calc_curb65",
    "calc_wells_pe",
    "calc_cha2ds2_vasc",
    "calc_anion_gap",
    "calc_cockcroft_gault",
    "ANION_GAP_REFERENCE_RANGE",
]

# ---------------------------------------------------------------------------
# Shared input types (also reused by the MCP server for tool schemas)
# ---------------------------------------------------------------------------

AdultAge = Annotated[int, Field(ge=18, le=130, description="Age in years (adults only, 18-130).")]
BinarySex = Literal["male", "female"]

BunMgDl = Annotated[float, Field(ge=0, le=300, description="Blood urea nitrogen, mg/dL.")]
RespiratoryRate = Annotated[int, Field(ge=0, le=80, description="Respiratory rate, breaths/min.")]
Systolic = Annotated[int, Field(ge=0, le=300, description="Systolic blood pressure, mmHg.")]
Diastolic = Annotated[int, Field(ge=0, le=200, description="Diastolic blood pressure, mmHg.")]

SodiumMeqL = Annotated[float, Field(ge=90, le=200, description="Serum sodium, mEq/L (= mmol/L).")]
ChlorideMeqL = Annotated[float, Field(ge=50, le=150, description="Serum chloride, mEq/L.")]
BicarbonateMeqL = Annotated[float, Field(ge=1, le=60, description="Serum bicarbonate (total CO2), mEq/L.")]
AlbuminGDl = Annotated[float, Field(ge=0.5, le=7.0, description="Serum albumin, g/dL.")]

WeightKg = Annotated[float, Field(gt=0, le=500, description="Body weight, kg (must be > 0).")]
CreatinineMgDl = Annotated[
    float, Field(gt=0, le=30, description="Serum creatinine, mg/dL (must be > 0).")
]

# Lab-dependent. Commonly cited range for modern ion-selective-electrode analysers
# when potassium is excluded; replace with your lab's range if it differs.
ANION_GAP_REFERENCE_RANGE: tuple[float, float] = (4.0, 12.0)


class CalculatorResult(BaseModel):
    """Uniform, JSON-serialisable output for every calculator."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calculator: str
    value: int | float = Field(description="Primary result (score or computed quantity).")
    unit: str
    risk_category: str = Field(description="Machine-readable category, e.g. 'low', 'high'.")
    interpretation: str = Field(description="Concise clinical interpretation.")
    components: dict[str, int | float] = Field(
        description="Points per criterion, or intermediate values."
    )
    inputs: dict[str, Any] = Field(description="Validated inputs echoed back.")
    formula: str
    reference: str
    details: dict[str, Any] = Field(default_factory=dict, description="Secondary outputs.")


# ---------------------------------------------------------------------------
# CURB-65
# ---------------------------------------------------------------------------


@validate_call
def calc_curb65(
    confusion: bool,
    bun_mg_dl: BunMgDl,
    respiratory_rate: RespiratoryRate,
    sbp: Systolic,
    dbp: Diastolic,
    age: AdultAge,
) -> CalculatorResult:
    """CURB-65 severity score for community-acquired pneumonia (0-5).

    One point each for:
      C  new confusion
      U  BUN > 19 mg/dL (urea > 7 mmol/L)
      R  respiratory rate >= 30/min
      B  SBP < 90 mmHg or DBP <= 60 mmHg
      65 age >= 65 years

    Interpretation: 0-1 low (consider outpatient care); 2 moderate (consider
    hospital admission or closely supervised outpatient care); 3-5 high
    (manage as severe pneumonia in hospital; assess for ICU, especially 4-5).
    """
    components = {
        "confusion": int(confusion),
        "bun_gt_19": int(bun_mg_dl > 19),
        "rr_ge_30": int(respiratory_rate >= 30),
        "low_bp": int(sbp < 90 or dbp <= 60),
        "age_ge_65": int(age >= 65),
    }
    score = sum(components.values())

    if score <= 1:
        category, text = "low", "Low severity; consider outpatient management."
    elif score == 2:
        category, text = (
            "moderate",
            "Moderate severity; consider hospital admission or closely supervised outpatient care.",
        )
    else:
        category, text = (
            "high",
            "High severity; manage as severe pneumonia in hospital and assess for ICU care"
            + (" (score 4-5)." if score >= 4 else "."),
        )

    return CalculatorResult(
        calculator="curb65",
        value=score,
        unit="points",
        risk_category=category,
        interpretation=f"CURB-65 {score}/5. {text}",
        components=components,
        inputs={
            "confusion": confusion,
            "bun_mg_dl": bun_mg_dl,
            "respiratory_rate": respiratory_rate,
            "sbp": sbp,
            "dbp": dbp,
            "age": age,
        },
        formula="1 point each: confusion; BUN > 19 mg/dL; RR >= 30; SBP < 90 or DBP <= 60; age >= 65",
        reference="Lim WS et al. Thorax 2003;58:377-382.",
    )


# ---------------------------------------------------------------------------
# Wells score for PE
# ---------------------------------------------------------------------------

_WELLS_POINTS: dict[str, float] = {
    "clinical_signs_dvt": 3.0,
    "pe_most_likely": 3.0,
    "hr_gt_100": 1.5,
    "immobilization_or_surgery": 1.5,
    "previous_pe_dvt": 1.5,
    "hemoptysis": 1.0,
    "malignancy": 1.0,
}


@validate_call
def calc_wells_pe(
    clinical_signs_dvt: bool,
    pe_most_likely: bool,
    hr_gt_100: bool,
    immobilization_or_surgery: bool,
    previous_pe_dvt: bool,
    hemoptysis: bool,
    malignancy: bool,
) -> CalculatorResult:
    """Wells score for pulmonary embolism (0-12.5).

    Points:
      3.0  clinical signs/symptoms of DVT
      3.0  PE is the most likely diagnosis (alternative diagnosis less likely)
      1.5  heart rate > 100/min
      1.5  immobilisation >= 3 days or surgery in the previous 4 weeks
      1.5  previous PE or DVT
      1.0  haemoptysis
      1.0  malignancy (on treatment, treated in last 6 months, or palliative)

    Three-tier: < 2 low; 2-6 moderate; > 6 high.
    Two-tier:   <= 4 PE unlikely; > 4 PE likely.
    """
    inputs = {
        "clinical_signs_dvt": clinical_signs_dvt,
        "pe_most_likely": pe_most_likely,
        "hr_gt_100": hr_gt_100,
        "immobilization_or_surgery": immobilization_or_surgery,
        "previous_pe_dvt": previous_pe_dvt,
        "hemoptysis": hemoptysis,
        "malignancy": malignancy,
    }
    components = {k: (_WELLS_POINTS[k] if v else 0.0) for k, v in inputs.items()}
    score = sum(components.values())

    if score < 2:
        three_tier = "low"
    elif score <= 6:
        three_tier = "moderate"
    else:
        three_tier = "high"
    two_tier = "pe_likely" if score > 4 else "pe_unlikely"

    next_step = (
        "PE likely: proceed to CT pulmonary angiography (or V/Q if CTPA contraindicated)."
        if two_tier == "pe_likely"
        else "PE unlikely: D-dimer to rule out; consider PERC if pretest probability is very low."
    )

    return CalculatorResult(
        calculator="wells_pe",
        value=score,
        unit="points",
        risk_category=three_tier,
        interpretation=(
            f"Wells PE {score:g}. Three-tier: {three_tier} probability. "
            f"Two-tier: {two_tier.replace('_', ' ')}. {next_step}"
        ),
        components=components,
        inputs=inputs,
        formula=(
            "DVT signs 3; PE most likely 3; HR > 100 1.5; immobilisation/surgery 1.5; "
            "previous PE/DVT 1.5; haemoptysis 1; malignancy 1. "
            "3-tier: <2 low, 2-6 moderate, >6 high. 2-tier: <=4 unlikely, >4 likely."
        ),
        reference="Wells PS et al. Thromb Haemost 2000;83:416-420.",
        details={"three_tier": three_tier, "two_tier": two_tier},
    )


# ---------------------------------------------------------------------------
# CHA2DS2-VASc
# ---------------------------------------------------------------------------


@validate_call
def calc_cha2ds2_vasc(
    chf: bool,
    hypertension: bool,
    age: AdultAge,
    diabetes: bool,
    stroke_tia_te: bool,
    vascular_disease: bool,
    sex: BinarySex,
) -> CalculatorResult:
    """CHA2DS2-VASc stroke risk score in non-valvular atrial fibrillation (0-9).

    Points:
      C   congestive heart failure / LV dysfunction       1
      H   hypertension                                     1
      A2  age >= 75                                        2
      D   diabetes mellitus                                1
      S2  prior stroke / TIA / thromboembolism             2
      V   vascular disease (prior MI, PAD, aortic plaque)  1
      A   age 65-74                                        1
      Sc  sex category female                              1

    Female sex is a risk modifier, not an independent risk factor, so the
    category is based on the score excluding the sex point:
      0 low (anticoagulation generally not indicated)
      1 intermediate (consider oral anticoagulation)
      >= 2 high (oral anticoagulation recommended)
    i.e. men 0 / women 1 low; men 1 / women 2 intermediate; men >= 2 / women >= 3 high.
    Note: the 2024 ESC AF guideline uses CHA2DS2-VA, which drops the sex point.
    """
    components = {
        "chf": int(chf),
        "hypertension": int(hypertension),
        "age_ge_75": 2 if age >= 75 else 0,
        "diabetes": int(diabetes),
        "stroke_tia_te": 2 if stroke_tia_te else 0,
        "vascular_disease": int(vascular_disease),
        "age_65_74": 1 if 65 <= age <= 74 else 0,
        "sex_female": int(sex == "female"),
    }
    score = sum(components.values())
    non_sex_score = score - components["sex_female"]

    if non_sex_score == 0:
        category, text = "low", "Low stroke risk; oral anticoagulation generally not recommended."
    elif non_sex_score == 1:
        category, text = (
            "intermediate",
            "Intermediate stroke risk; consider oral anticoagulation, weighing bleeding risk.",
        )
    else:
        category, text = (
            "high",
            "High stroke risk; oral anticoagulation recommended unless contraindicated.",
        )

    return CalculatorResult(
        calculator="cha2ds2_vasc",
        value=score,
        unit="points",
        risk_category=category,
        interpretation=f"CHA2DS2-VASc {score}/9 ({non_sex_score} excluding sex). {text}",
        components=components,
        inputs={
            "chf": chf,
            "hypertension": hypertension,
            "age": age,
            "diabetes": diabetes,
            "stroke_tia_te": stroke_tia_te,
            "vascular_disease": vascular_disease,
            "sex": sex,
        },
        formula=(
            "CHF 1; HTN 1; age >= 75 2; DM 1; stroke/TIA/TE 2; vascular disease 1; "
            "age 65-74 1; female 1. Category uses score excluding the sex point."
        ),
        reference="Lip GYH et al. Chest 2010;137:263-272.",
        details={"score_excluding_sex": non_sex_score},
    )


# ---------------------------------------------------------------------------
# Anion gap
# ---------------------------------------------------------------------------


@validate_call
def calc_anion_gap(
    sodium: SodiumMeqL,
    chloride: ChlorideMeqL,
    bicarbonate: BicarbonateMeqL,
    albumin_g_dl: AlbuminGDl | None = None,
) -> CalculatorResult:
    """Serum anion gap, with optional albumin correction (Figge).

      AG           = Na - (Cl + HCO3)                    [mEq/L]
      corrected AG = AG + 2.5 * (4.0 - albumin [g/dL])   (only if albumin given)

    The category uses the corrected AG when albumin is supplied, because
    hypoalbuminaemia masks a raised gap. Reference range is lab-dependent
    (default 4-12 mEq/L, see ANION_GAP_REFERENCE_RANGE).
    """
    ag = round(sodium - (chloride + bicarbonate), 1)
    corrected = round(ag + 2.5 * (4.0 - albumin_g_dl), 1) if albumin_g_dl is not None else None
    assessed = corrected if corrected is not None else ag
    low, high = ANION_GAP_REFERENCE_RANGE
    label = "Albumin-corrected AG" if corrected is not None else "AG"

    if assessed > high:
        category = "elevated"
        text = (
            f"{label} {assessed:g} mEq/L is elevated: suggests high anion gap metabolic acidosis "
            "(e.g. lactate, ketones, renal failure, toxic alcohols, salicylates)."
        )
    elif assessed < low:
        category = "low"
        text = (
            f"{label} {assessed:g} mEq/L is low: consider hypoalbuminaemia (if uncorrected), "
            "paraproteinaemia, or laboratory error."
        )
    else:
        category = "normal"
        text = f"{label} {assessed:g} mEq/L is within the reference range ({low:g}-{high:g})."

    components: dict[str, int | float] = {"anion_gap": ag}
    if corrected is not None:
        components["albumin_corrected_anion_gap"] = corrected

    return CalculatorResult(
        calculator="anion_gap",
        value=ag,
        unit="mEq/L",
        risk_category=category,
        interpretation=text,
        components=components,
        inputs={
            "sodium": sodium,
            "chloride": chloride,
            "bicarbonate": bicarbonate,
            "albumin_g_dl": albumin_g_dl,
        },
        formula="AG = Na - (Cl + HCO3); corrected AG = AG + 2.5 * (4.0 - albumin g/dL)",
        reference="Figge J et al. Crit Care Med 1998;26:1807-1810.",
        details={
            "corrected_anion_gap": corrected,
            "reference_range": [low, high],
            "assessed_value": assessed,
        },
    )


# ---------------------------------------------------------------------------
# Cockcroft-Gault
# ---------------------------------------------------------------------------


@validate_call
def calc_cockcroft_gault(
    age: AdultAge,
    weight_kg: WeightKg,
    serum_creatinine_mg_dl: CreatinineMgDl,
    sex: BinarySex,
) -> CalculatorResult:
    """Estimated creatinine clearance (Cockcroft-Gault), mL/min.

      CrCl = ((140 - age) * weight_kg) / (72 * SCr_mg_dl)   x 0.85 if female

    Uses the weight supplied (actual body weight unless the caller passes
    ideal/adjusted weight; consider those in obesity). Not BSA-normalised;
    intended mainly for drug dosing. Categories use KDIGO GFR bands as an
    approximation.
    """
    sex_factor = 0.85 if sex == "female" else 1.0
    crcl = round(((140 - age) * weight_kg) / (72 * serum_creatinine_mg_dl) * sex_factor, 1)

    if crcl >= 90:
        category, text = "normal_or_high", "Normal or high clearance (>= 90 mL/min)."
    elif crcl >= 60:
        category, text = "mildly_decreased", "Mildly decreased clearance (60-89 mL/min)."
    elif crcl >= 30:
        category, text = (
            "moderately_decreased",
            "Moderately decreased clearance (30-59 mL/min); check renal dose adjustments.",
        )
    elif crcl >= 15:
        category, text = (
            "severely_decreased",
            "Severely decreased clearance (15-29 mL/min); renal dose adjustment likely required.",
        )
    else:
        category, text = (
            "kidney_failure_range",
            "Clearance < 15 mL/min (kidney failure range); many drugs contraindicated or need major adjustment.",
        )

    return CalculatorResult(
        calculator="cockcroft_gault",
        value=crcl,
        unit="mL/min",
        risk_category=category,
        interpretation=f"Estimated CrCl {crcl:g} mL/min. {text}",
        components={"sex_factor": sex_factor},
        inputs={
            "age": age,
            "weight_kg": weight_kg,
            "serum_creatinine_mg_dl": serum_creatinine_mg_dl,
            "sex": sex,
        },
        formula="CrCl = ((140 - age) * weight_kg) / (72 * SCr) x 0.85 if female",
        reference="Cockcroft DW, Gault MH. Nephron 1976;16:31-41.",
    )
