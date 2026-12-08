"""Record the executor's gold-free reconciliation of unfinished continuations."""
from prepare_review import HERE
from prepare import rows, write


REASONS = {
    "V0015": "The formal response begins a substantive product-mechanism analysis and clips the link to the reagent choice.",
    "V0070": "The formal response starts applying the actual compounds' classifications to the yield ordering and stops mid-analysis.",
    "V0179": "The formal response resumes the combustion calculation and stops before the new total and comparison.",
    "V0200": "The formal response resumes evaluating actual stereochemical options and stops mid-evaluation.",
    "V0229": "The formal response restarts the actual star ordering and stops during the second star.",
    "V0254": "The formal response resolves only the first reagent and cuts off its second-reagent reasoning.",
    "V0262": "The formal response begins enumerating the actual spin configurations and the energy comparison is unfinished.",
    "V0266": "The formal response begins applying the cyanohydrin mechanism to actual reactants and stops before resolving the requested reagents.",
    "V0287": "The formal response starts another actual option synthesis with a different structural interpretation and is cut off.",
    "V0327": "The formal response reopens the timing interpretation used to determine the band ratio and cuts off during the clarifications.",
    "V0339": "The formal response applies the conversions to the actual stars and cuts off before the second abundance and final ratio.",
    "V0350": "The formal response restarts the actual option distance calculations and ends partway through the first.",
    "V0353": "The model introduces another reaction pathway after the earlier choice and is still developing the product count when cut off.",
    "V0375": "The formal response restarts the diffraction calculation and cuts off the second expression.",
    "V0405": "The formal response starts deriving products from the actual attack sites and stops before the second product is complete.",
    "V0410": "The formal response restarts the actual reagent sequence and is still deriving the intermediate at cutoff.",
    "V0413": "The formal response recomputes the actual star comparisons and ends during the fourth value.",
    "V0418": "The formal response resolves only one reaction and restarts analysis of the remaining reagent pair.",
    "V0443": "The formal response recomputes actual option densities and stops before the comparison is resolved.",
    "V0494": "The formal response restarts the actual stereocenter analysis and stops at the first center.",
    "V0524": "The formal response starts comparing the actual four compounds and stops during the third.",
    "V0550": "The formal response resumes building the actual product and cuts off while deriving the structure before resolving stereochemistry.",
    "V0575": "The formal response restarts the actual star detectability comparisons and stops before the full set is evaluated.",
}


def main():
    projected = {x["id"]: x for part in (1, 2, 3) for x in rows(HERE / f"blind_{part}.jsonl")}
    original = {x["id"]: x for part in (1, 2, 3) for x in rows(HERE / f"review_{part}.jsonl")}
    amended = []
    for i, reason in REASONS.items():
        first = original[i]
        text = projected[i]["completion"]
        assert first["prediction"] is not None
        start = first["support_start"]
        end = len(text)
        amended.append(dict(id=i, first_review_prediction=first["prediction"], prediction=None,
                            support=text[start:end], support_start=start, support_end=end, reason=reason))
    write(HERE / "integrator_overrides.jsonl", amended)


if __name__ == "__main__":
    main()
