"""Clinical calculators MCP server.

Run from the project root:
    uv run python -m mcp_servers.clinical_calc_mcp.server

Every tool is a thin wrapper over a pure function in `calculators.py`, has the
same name, and returns a JSON dict with: calculator, value, unit,
risk_category, interpretation, components, inputs, formula, reference, details.
Invalid inputs raise and are reported to the client as a tool error.
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from mcp_servers.clinical_calc_mcp import calculators as calc
from mcp_servers.clinical_calc_mcp.calculators import (
    AdultAge,
    AlbuminGDl,
    BicarbonateMeqL,
    BinarySex,
    BunMgDl,
    ChlorideMeqL,
    CreatinineMgDl,
    Diastolic,
    RespiratoryRate,
    SodiumMeqL,
    Systolic,
    WeightKg,
)

mcp = FastMCP("clinical_calc_mcp")

# Described boolean criteria, so the tool schema tells the LLM what each flag means.
Confusion = Annotated[bool, Field(description="New-onset confusion or disorientation.")]
DvtSigns = Annotated[bool, Field(description="Clinical signs/symptoms of DVT (leg swelling, pain on palpation of deep veins).")]
PeMostLikely = Annotated[bool, Field(description="PE is the most likely diagnosis; alternatives are less likely.")]
HrGt100 = Annotated[bool, Field(description="Heart rate > 100 beats/min.")]
ImmobilizationOrSurgery = Annotated[bool, Field(description="Immobilisation >= 3 days or surgery in the previous 4 weeks.")]
PreviousPeDvt = Annotated[bool, Field(description="Previous objectively diagnosed PE or DVT.")]
Hemoptysis = Annotated[bool, Field(description="Haemoptysis.")]
Malignancy = Annotated[bool, Field(description="Active cancer: on treatment, treated within 6 months, or palliative.")]
Chf = Annotated[bool, Field(description="Congestive heart failure or LV systolic dysfunction.")]
Hypertension = Annotated[bool, Field(description="History of hypertension.")]
Diabetes = Annotated[bool, Field(description="Diabetes mellitus.")]
StrokeTiaTe = Annotated[bool, Field(description="Prior stroke, TIA or systemic thromboembolism.")]
VascularDisease = Annotated[bool, Field(description="Prior MI, peripheral artery disease or aortic plaque.")]
Sex = Annotated[BinarySex, Field(description="'male' or 'female'.")]

Result = dict[str, Any]


@mcp.tool(name="calc_curb65")
def curb65_tool(
    confusion: Confusion,
    bun_mg_dl: BunMgDl,
    respiratory_rate: RespiratoryRate,
    sbp: Systolic,
    dbp: Diastolic,
    age: AdultAge,
) -> Result:
    """CURB-65 severity score for adult community-acquired pneumonia.

    Use when a patient has suspected or confirmed pneumonia and the site of
    care (outpatient, ward or ICU) must be decided.
    Score 0-5: 0-1 low, 2 moderate, 3-5 high severity.
    """
    return calc.calc_curb65(confusion, bun_mg_dl, respiratory_rate, sbp, dbp, age).model_dump(mode="json")


@mcp.tool(name="calc_wells_pe")
def wells_pe_tool(
    clinical_signs_dvt: DvtSigns,
    pe_most_likely: PeMostLikely,
    hr_gt_100: HrGt100,
    immobilization_or_surgery: ImmobilizationOrSurgery,
    previous_pe_dvt: PreviousPeDvt,
    hemoptysis: Hemoptysis,
    malignancy: Malignancy,
) -> Result:
    """Wells score for pulmonary embolism pretest probability (adults).

    Use when PE is suspected (dyspnoea, pleuritic chest pain, tachycardia,
    hypoxia) to choose between D-dimer and CT pulmonary angiography.
    Returns three-tier (low/moderate/high) and two-tier (likely/unlikely) results.
    """
    return calc.calc_wells_pe(
        clinical_signs_dvt,
        pe_most_likely,
        hr_gt_100,
        immobilization_or_surgery,
        previous_pe_dvt,
        hemoptysis,
        malignancy,
    ).model_dump(mode="json")


@mcp.tool(name="calc_cha2ds2_vasc")
def cha2ds2_vasc_tool(
    chf: Chf,
    hypertension: Hypertension,
    age: AdultAge,
    diabetes: Diabetes,
    stroke_tia_te: StrokeTiaTe,
    vascular_disease: VascularDisease,
    sex: Sex,
) -> Result:
    """CHA2DS2-VASc stroke risk score for adults with non-valvular atrial fibrillation.

    Use to decide whether oral anticoagulation is indicated in AF or flutter.
    Score 0-9; the risk category ignores the female-sex point.
    """
    return calc.calc_cha2ds2_vasc(
        chf, hypertension, age, diabetes, stroke_tia_te, vascular_disease, sex
    ).model_dump(mode="json")


@mcp.tool(name="calc_anion_gap")
def anion_gap_tool(
    sodium: SodiumMeqL,
    chloride: ChlorideMeqL,
    bicarbonate: BicarbonateMeqL,
    albumin_g_dl: AlbuminGDl | None = None,
) -> Result:
    """Serum anion gap, optionally albumin-corrected (Figge).

    Use when evaluating metabolic acidosis or an abnormal metabolic panel.
    Pass albumin_g_dl whenever available, because hypoalbuminaemia hides a raised gap.
    """
    return calc.calc_anion_gap(sodium, chloride, bicarbonate, albumin_g_dl).model_dump(mode="json")


@mcp.tool(name="calc_cockcroft_gault")
def cockcroft_gault_tool(
    age: AdultAge,
    weight_kg: WeightKg,
    serum_creatinine_mg_dl: CreatinineMgDl,
    sex: Sex,
) -> Result:
    """Estimated creatinine clearance (Cockcroft-Gault) in mL/min for adults.

    Use for renal drug-dose adjustment. Serum creatinine must be in mg/dL
    (divide umol/L by 88.4). Not intended for CKD staging.
    """
    return calc.calc_cockcroft_gault(age, weight_kg, serum_creatinine_mg_dl, sex).model_dump(mode="json")


if __name__ == "__main__":
    mcp.run()
