
def fuse_predictions(image=None, audio=None):

    evidence = {
        name: result
        for name, result in [
            ("image", image),
            ("audio", audio)
        ]
        if result is not None
    }

    if not evidence:
        raise ValueError("At least one modality is required")

    def response(status, prediction, confidence, explanation):
        return {
            "success": True,
            "algorithm": "Confidence-aware decision fusion",
            "modalities_used": list(evidence.keys()),
            "fusion_mode": (
                "multimodal"
                if len(evidence) == 2
                else "single_modality"
            ),
            "status": status,
            "prediction": prediction,
            "confidence": confidence,
            "explanation": explanation,
            "review_required": status != "known_species",
            "evidence": evidence
        }

    # Single modality fallback
    if len(evidence) == 1:

        name, result = next(iter(evidence.items()))

        return response(
            result["status"],
            result["prediction"],
            result["confidence"],
            f"Only {name} evidence is available. "
            "Cross-modal confirmation is unavailable."
        )

    image_status = image["status"]
    audio_status = audio["status"]

    image_species = image.get("candidate_species")
    audio_species = audio.get("candidate_species")

    # Both modalities agree on a known species
    if (
        image_status == "known_species"
        and audio_status == "known_species"
    ):

        if image_species == audio_species:

            confidence = (
                float(image["confidence"])
                + float(audio["confidence"])
            ) / 2

            return response(
                "known_species",
                image_species,
                round(confidence, 4),
                "Visual and acoustic models agree "
                "on the same species."
            )

        return response(
            "ambiguous",
            "Conflicting species evidence",
            None,
            f"Image suggests {image_species}, "
            f"while audio suggests {audio_species}. "
            "Scientific review is required."
        )

    # Audio contains environmental noise
    if audio_status == "environmental_noise":

        if image_status == "known_species":

            return response(
                "known_species",
                image_species,
                image["confidence"],
                "Visual evidence supports the species. "
                "Environmental audio noise was excluded."
            )

        return response(
            image_status,
            image["prediction"],
            image["confidence"],
            "Audio contains environmental noise. "
            "Decision is based on visual evidence only."
        )

    # Both modalities contain unfamiliar patterns
    if (
        image_status == "unknown_candidate"
        and audio_status == "unknown_candidate"
    ):

        return response(
            "unknown_candidate",
            "Unfamiliar multimodal biological pattern",
            None,
            "Neither modality provides reliable known "
            "species recognition. Further investigation "
            "is required."
        )

    # Mixed confidence or unfamiliar evidence
    return response(
        "ambiguous",
        "Insufficient or inconsistent evidence",
        None,
        "The modalities do not provide consistent "
        "recognition. No species identity is forced."
    )
