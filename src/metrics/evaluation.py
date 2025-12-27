"""Comprehensive evaluation metrics for medical speech recognition."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from jiwer import compute_measures, wer, cer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logger = logging.getLogger(__name__)


class MedicalASRMetrics:
    """Comprehensive metrics for medical ASR evaluation."""

    def __init__(self) -> None:
        """Initialize metrics calculator."""
        # Medical terminology list for specialized evaluation
        self.medical_terms = {
            "cardiovascular": [
                "myocardial infarction", "hypertension", "hypotension",
                "tachycardia", "bradycardia", "arrhythmia", "angina",
                "atherosclerosis", "cardiomyopathy", "endocarditis"
            ],
            "respiratory": [
                "pneumonia", "asthma", "bronchitis", "emphysema",
                "dyspnea", "tachypnea", "hypoxia", "respiratory failure",
                "pneumothorax", "pleural effusion"
            ],
            "neurological": [
                "stroke", "seizure", "migraine", "epilepsy",
                "dementia", "alzheimer", "parkinson", "multiple sclerosis",
                "neuropathy", "encephalitis"
            ],
            "gastrointestinal": [
                "gastritis", "ulcer", "hepatitis", "cirrhosis",
                "pancreatitis", "cholecystitis", "appendicitis",
                "colitis", "diverticulitis", "hernia"
            ],
            "medications": [
                "acetaminophen", "ibuprofen", "aspirin", "morphine",
                "insulin", "metformin", "lisinopril", "atorvastatin",
                "warfarin", "prednisone"
            ]
        }

    def compute_wer(
        self,
        reference: Union[str, List[str]],
        hypothesis: Union[str, List[str]],
    ) -> float:
        """Compute Word Error Rate.

        Args:
            reference: Ground truth text(s)
            hypothesis: Predicted text(s)

        Returns:
            Word Error Rate
        """
        return wer(reference, hypothesis)

    def compute_cer(
        self,
        reference: Union[str, List[str]],
        hypothesis: Union[str, List[str]],
    ) -> float:
        """Compute Character Error Rate.

        Args:
            reference: Ground truth text(s)
            hypothesis: Predicted text(s)

        Returns:
            Character Error Rate
        """
        return cer(reference, hypothesis)

    def compute_detailed_metrics(
        self,
        reference: Union[str, List[str]],
        hypothesis: Union[str, List[str]],
    ) -> Dict[str, float]:
        """Compute detailed ASR metrics.

        Args:
            reference: Ground truth text(s)
            hypothesis: Predicted text(s)

        Returns:
            Dictionary with detailed metrics
        """
        measures = compute_measures(reference, hypothesis)
        
        return {
            "wer": measures["wer"],
            "cer": measures["cer"],
            "mer": measures["mer"],  # Match Error Rate
            "wil": measures["wil"],  # Word Information Lost
            "wip": measures["wip"],  # Word Information Preserved
            "hits": measures["hits"],
            "substitutions": measures["substitutions"],
            "deletions": measures["deletions"],
            "insertions": measures["insertions"],
        }

    def compute_medical_term_accuracy(
        self,
        reference: Union[str, List[str]],
        hypothesis: Union[str, List[str]],
    ) -> Dict[str, Dict[str, float]]:
        """Compute accuracy for medical terminology.

        Args:
            reference: Ground truth text(s)
            hypothesis: Predicted text(s)

        Returns:
            Dictionary with medical term accuracy by category
        """
        # Convert to lists if strings
        if isinstance(reference, str):
            reference = [reference]
        if isinstance(hypothesis, str):
            hypothesis = [hypothesis]

        results = {}
        
        for category, terms in self.medical_terms.items():
            category_results = {
                "total_terms": 0,
                "correct_terms": 0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
            
            # Count terms in reference and hypothesis
            ref_terms = []
            hyp_terms = []
            
            for ref, hyp in zip(reference, hypothesis):
                ref_lower = ref.lower()
                hyp_lower = hyp.lower()
                
                for term in terms:
                    ref_terms.append(1 if term in ref_lower else 0)
                    hyp_terms.append(1 if term in hyp_lower else 0)
            
            if ref_terms:
                category_results["total_terms"] = sum(ref_terms)
                category_results["correct_terms"] = sum(
                    r and h for r, h in zip(ref_terms, hyp_terms)
                )
                category_results["accuracy"] = accuracy_score(ref_terms, hyp_terms)
                
                precision, recall, f1, _ = precision_recall_fscore_support(
                    ref_terms, hyp_terms, average="binary", zero_division=0
                )
                category_results["precision"] = precision
                category_results["recall"] = recall
                category_results["f1"] = f1
            
            results[category] = category_results
        
        return results

    def compute_speaker_diarization_metrics(
        self,
        reference_speakers: List[Dict[str, any]],
        predicted_speakers: List[Dict[str, any]],
        tolerance: float = 0.5,
    ) -> Dict[str, float]:
        """Compute speaker diarization metrics.

        Args:
            reference_speakers: Ground truth speaker segments
            predicted_speakers: Predicted speaker segments
            tolerance: Time tolerance for matching segments (seconds)

        Returns:
            Dictionary with diarization metrics
        """
        # Convert to time-based format
        ref_segments = [(seg["start"], seg["end"], seg["speaker"]) for seg in reference_speakers]
        pred_segments = [(seg["start"], seg["end"], seg["speaker"]) for seg in predicted_speakers]
        
        # Compute overlap-based metrics
        total_ref_time = sum(end - start for start, end, _ in ref_segments)
        total_pred_time = sum(end - start for start, end, _ in pred_segments)
        
        # Calculate overlaps
        overlaps = []
        for ref_start, ref_end, ref_speaker in ref_segments:
            for pred_start, pred_end, pred_speaker in pred_segments:
                overlap_start = max(ref_start, pred_start)
                overlap_end = min(ref_end, pred_end)
                if overlap_start < overlap_end:
                    overlap_duration = overlap_end - overlap_start
                    speaker_match = 1 if ref_speaker == pred_speaker else 0
                    overlaps.append((overlap_duration, speaker_match))
        
        total_overlap = sum(duration for duration, _ in overlaps)
        correct_overlap = sum(duration for duration, match in overlaps if match)
        
        # Calculate metrics
        precision = correct_overlap / total_pred_time if total_pred_time > 0 else 0.0
        recall = correct_overlap / total_ref_time if total_ref_time > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_overlap": total_overlap,
            "correct_overlap": correct_overlap,
        }

    def compute_confidence_calibration(
        self,
        predictions: List[Dict[str, any]],
        references: List[str],
    ) -> Dict[str, float]:
        """Compute confidence calibration metrics.

        Args:
            predictions: List of prediction dictionaries with confidence scores
            references: Ground truth texts
            tolerance: Tolerance for considering predictions correct

        Returns:
            Dictionary with calibration metrics
        """
        confidences = []
        correct_flags = []
        
        for pred, ref in zip(predictions, references):
            confidences.append(pred.get("confidence", 0.0))
            
            # Check if prediction is correct (simplified)
            pred_text = pred.get("text", "").lower().strip()
            ref_text = ref.lower().strip()
            is_correct = pred_text == ref_text
            correct_flags.append(is_correct)
        
        # Compute calibration metrics
        confidences = np.array(confidences)
        correct_flags = np.array(correct_flags)
        
        # Expected Calibration Error (ECE)
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correct_flags[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        # Reliability diagram data
        reliability_data = []
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            if in_bin.sum() > 0:
                accuracy_in_bin = correct_flags[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                count_in_bin = in_bin.sum()
                reliability_data.append({
                    "confidence": avg_confidence_in_bin,
                    "accuracy": accuracy_in_bin,
                    "count": count_in_bin,
                })
        
        return {
            "ece": ece,
            "reliability_data": reliability_data,
            "mean_confidence": confidences.mean(),
            "mean_accuracy": correct_flags.mean(),
        }

    def compute_comprehensive_metrics(
        self,
        references: List[str],
        predictions: List[Dict[str, any]],
        reference_speakers: Optional[List[List[Dict[str, any]]]] = None,
    ) -> Dict[str, any]:
        """Compute comprehensive evaluation metrics.

        Args:
            references: Ground truth texts
            predictions: List of prediction dictionaries
            reference_speakers: Ground truth speaker segments (optional)

        Returns:
            Dictionary with all computed metrics
        """
        # Extract hypothesis texts
        hypotheses = [pred.get("text", "") for pred in predictions]
        
        # Basic ASR metrics
        basic_metrics = self.compute_detailed_metrics(references, hypotheses)
        
        # Medical term accuracy
        medical_metrics = self.compute_medical_term_accuracy(references, hypotheses)
        
        # Confidence calibration
        calibration_metrics = self.compute_confidence_calibration(predictions, references)
        
        # Speaker diarization metrics (if available)
        diarization_metrics = {}
        if reference_speakers:
            predicted_speakers = [pred.get("speakers", []) for pred in predictions]
            diarization_metrics = self.compute_speaker_diarization_metrics(
                [seg for speaker_list in reference_speakers for seg in speaker_list],
                [seg for speaker_list in predicted_speakers for seg in speaker_list],
            )
        
        return {
            "basic_metrics": basic_metrics,
            "medical_metrics": medical_metrics,
            "calibration_metrics": calibration_metrics,
            "diarization_metrics": diarization_metrics,
        }

    def generate_evaluation_report(
        self,
        metrics: Dict[str, any],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate a comprehensive evaluation report.

        Args:
            metrics: Computed metrics dictionary
            output_path: Path to save report (optional)

        Returns:
            Formatted report string
        """
        report_lines = [
            "=" * 60,
            "MEDICAL SPEECH RECOGNITION EVALUATION REPORT",
            "=" * 60,
            "",
        ]
        
        # Basic metrics
        basic = metrics["basic_metrics"]
        report_lines.extend([
            "BASIC ASR METRICS:",
            f"  Word Error Rate (WER): {basic['wer']:.4f}",
            f"  Character Error Rate (CER): {basic['cer']:.4f}",
            f"  Match Error Rate (MER): {basic['mer']:.4f}",
            f"  Word Information Lost (WIL): {basic['wil']:.4f}",
            f"  Word Information Preserved (WIP): {basic['wip']:.4f}",
            f"  Hits: {basic['hits']}",
            f"  Substitutions: {basic['substitutions']}",
            f"  Deletions: {basic['deletions']}",
            f"  Insertions: {basic['insertions']}",
            "",
        ])
        
        # Medical metrics
        medical = metrics["medical_metrics"]
        report_lines.extend([
            "MEDICAL TERMINOLOGY ACCURACY:",
        ])
        
        for category, cat_metrics in medical.items():
            report_lines.extend([
                f"  {category.upper()}:",
                f"    Accuracy: {cat_metrics['accuracy']:.4f}",
                f"    Precision: {cat_metrics['precision']:.4f}",
                f"    Recall: {cat_metrics['recall']:.4f}",
                f"    F1-Score: {cat_metrics['f1']:.4f}",
                f"    Correct Terms: {cat_metrics['correct_terms']}/{cat_metrics['total_terms']}",
            ])
        
        report_lines.append("")
        
        # Calibration metrics
        calibration = metrics["calibration_metrics"]
        report_lines.extend([
            "CONFIDENCE CALIBRATION:",
            f"  Expected Calibration Error (ECE): {calibration['ece']:.4f}",
            f"  Mean Confidence: {calibration['mean_confidence']:.4f}",
            f"  Mean Accuracy: {calibration['mean_accuracy']:.4f}",
            "",
        ])
        
        # Diarization metrics (if available)
        if metrics["diarization_metrics"]:
            diarization = metrics["diarization_metrics"]
            report_lines.extend([
                "SPEAKER DIARIZATION:",
                f"  Precision: {diarization['precision']:.4f}",
                f"  Recall: {diarization['recall']:.4f}",
                f"  F1-Score: {diarization['f1']:.4f}",
                f"  Correct Overlap: {diarization['correct_overlap']:.2f}s",
                f"  Total Overlap: {diarization['total_overlap']:.2f}s",
                "",
            ])
        
        report_lines.extend([
            "=" * 60,
            "END OF REPORT",
            "=" * 60,
        ])
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            logger.info(f"Evaluation report saved to: {output_path}")
        
        return report
