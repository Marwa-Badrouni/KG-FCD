# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def run_kg_fcd(
    reference_path: str,
    current_path: str,
    kg_path: str,
    feature_map_path: Optional[str] = None,
    jsd_threshold: float = 0.10,
    bins: int = 20,
    bfs_depth: int = 2,
    detector: str = "adwin",
    error_column: Optional[str] = None,
    client_id: str = "client_1"
) -> Dict[str, object]:

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    errors = None
    if error_column:
        if error_column not in current.columns:
            raise ValueError(f"Error column '{error_column}' not found in current.csv")
        errors = current[error_column].dropna().astype(int).tolist()

    graph = load_knowledge_graph(kg_path)
    feature_columns = [
        c for c in reference.columns
        if c in current.columns
        and pd.api.types.is_numeric_dtype(reference[c])
        and pd.api.types.is_numeric_dtype(current[c])
        and c != error_column
    ]

    if not feature_columns:
        raise ValueError("No shared numeric feature columns found in the two CSV files.")

    feature_scores = analyze_feature_drift(
        reference[feature_columns],
        current[feature_columns],
        threshold=jsd_threshold,
        bins=bins
    )
    mapping = load_feature_mapping(feature_map_path, feature_columns)

    characterization = characterize_drift(
        feature_scores=feature_scores,
        feature_mapping=mapping,
        graph=graph,
        jsd_threshold=jsd_threshold,
        bfs_depth=bfs_depth
    )

    detector_result = run_error_detector(errors, detector_name=detector)

    return {
        "framework": "KG-FCD",
        "client_id": client_id,
        "detector": detector,
        "detector_result": detector_result,
        "jsd_threshold": jsd_threshold,
        "feature_jsd_scores": feature_scores,
        "characterization": characterization,
        "privacy_note": (
            "This report contains drift summaries and KG context only. "
            "Raw traffic records and the complete local KG are not exported."
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KG-FCD: Knowledge Graph-guided Federated Concept Drift"
    )
    parser.add_argument("--reference", required=True, help="Reference-window CSV")
    parser.add_argument("--current", required=True, help="Current-window CSV")
    parser.add_argument("--kg", required=True, help="Local KG edges CSV")
    parser.add_argument("--feature-map", default=None, help="Optional feature,node CSV")
    parser.add_argument("--detector", choices=["adwin", "ddm"], default="adwin")
    parser.add_argument("--error-column", default=None,
                        help="Optional binary prediction-error column (1=error, 0=correct)")
    parser.add_argument("--client-id", default="client_1")
    parser.add_argument("--jsd-threshold", type=float, default=0.10)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--bfs-depth", type=int, default=2)
    parser.add_argument("--output", default="kg_fcd_results")
    args = parser.parse_args()

    result = run_kg_fcd(
        reference_path=args.reference,
        current_path=args.current,
        kg_path=args.kg,
        feature_map_path=args.feature_map,
        jsd_threshold=args.jsd_threshold,
        bins=args.bins,
        bfs_depth=args.bfs_depth,
        detector=args.detector,
        error_column=args.error_column,
        client_id=args.client_id
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{args.client_id}_kg_fcd_report.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    scores = pd.DataFrame(
        [{"feature": f, "jsd": s} for f, s in result["feature_jsd_scores"].items()]
    ).sort_values("jsd", ascending=False)
    scores.to_csv(output_dir / f"{args.client_id}_feature_jsd.csv", index=False)

    print(json.dumps({
        "client_id": args.client_id,
        "detector_status": result["detector_result"]["status"],
        "drift_category": result["characterization"]["category"],
        "affected_features": list(result["characterization"]["affected_features"]),
        "report": str(json_path)
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
