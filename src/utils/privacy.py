"""Privacy and de-identification utilities for medical speech recognition."""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

logger = logging.getLogger(__name__)


class MedicalDeIdentifier:
    """De-identification utilities for medical speech recognition."""

    def __init__(self, use_presidio: bool = True) -> None:
        """Initialize de-identifier.

        Args:
            use_presidio: Whether to use Presidio for advanced de-identification
        """
        self.use_presidio = use_presidio
        
        if use_presidio:
            try:
                self.analyzer = AnalyzerEngine()
                self.anonymizer = AnonymizerEngine()
            except Exception as e:
                logger.warning(f"Could not initialize Presidio: {e}")
                self.use_presidio = False
        
        # Medical-specific patterns
        self.medical_patterns = {
            "patient_id": r"\b(?:patient|pt)\.?\s*(?:id|number)?\s*:?\s*(\d+)\b",
            "mrn": r"\b(?:mrn|medical\s+record\s+number)\s*:?\s*(\d+)\b",
            "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
            "phone": r"\b\d{3}-\d{3}-\d{4}\b",
            "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "date": r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
            "time": r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b",
        }
        
        # Common medical identifiers
        self.medical_identifiers = {
            "patient", "pt", "mrn", "medical record", "chart", "case",
            "admission", "discharge", "visit", "appointment", "consultation",
        }

    def deidentify_text(
        self,
        text: str,
        preserve_medical_terms: bool = True,
        custom_patterns: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """De-identify text while preserving medical terminology.

        Args:
            text: Input text to de-identify
            preserve_medical_terms: Whether to preserve medical terminology
            custom_patterns: Additional patterns to de-identify

        Returns:
            Dictionary with de-identified text and metadata
        """
        original_text = text
        deidentified_text = text
        identified_entities = []
        
        # Use Presidio if available
        if self.use_presidio:
            try:
                presidio_result = self._deidentify_with_presidio(text)
                deidentified_text = presidio_result["text"]
                identified_entities.extend(presidio_result["entities"])
            except Exception as e:
                logger.warning(f"Presidio de-identification failed: {e}")
        
        # Apply custom patterns
        custom_result = self._deidentify_with_patterns(
            deidentified_text,
            custom_patterns or {},
        )
        deidentified_text = custom_result["text"]
        identified_entities.extend(custom_result["entities"])
        
        # Apply medical-specific patterns
        medical_result = self._deidentify_medical_patterns(
            deidentified_text,
            preserve_medical_terms,
        )
        deidentified_text = medical_result["text"]
        identified_entities.extend(medical_result["entities"])
        
        return {
            "original_text": original_text,
            "deidentified_text": deidentified_text,
            "identified_entities": identified_entities,
            "deidentification_applied": len(identified_entities) > 0,
        }

    def _deidentify_with_presidio(self, text: str) -> Dict[str, Any]:
        """De-identify using Presidio.

        Args:
            text: Input text

        Returns:
            Dictionary with de-identified text and entities
        """
        # Analyze text for PII
        results = self.analyzer.analyze(
            text=text,
            language="en",
            entities=[
                "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD",
                "SSN", "IBAN_CODE", "IP_ADDRESS", "MEDICAL_LICENSE",
                "US_PASSPORT", "US_DRIVER_LICENSE", "DATE_TIME",
            ],
        )
        
        # Anonymize text
        anonymized_result = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
        )
        
        # Extract identified entities
        entities = []
        for result in results:
            entities.append({
                "type": result.entity_type,
                "start": result.start,
                "end": result.end,
                "text": text[result.start:result.end],
                "confidence": result.score,
            })
        
        return {
            "text": anonymized_result.text,
            "entities": entities,
        }

    def _deidentify_with_patterns(
        self,
        text: str,
        patterns: Dict[str, str],
    ) -> Dict[str, Any]:
        """De-identify using custom regex patterns.

        Args:
            text: Input text
            patterns: Dictionary of pattern names to regex patterns

        Returns:
            Dictionary with de-identified text and entities
        """
        deidentified_text = text
        entities = []
        
        for pattern_name, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    "type": pattern_name,
                    "start": match.start(),
                    "end": match.end(),
                    "text": match.group(),
                    "confidence": 1.0,
                })
                
                # Replace with placeholder
                placeholder = f"[{pattern_name.upper()}]"
                deidentified_text = deidentified_text.replace(match.group(), placeholder)
        
        return {
            "text": deidentified_text,
            "entities": entities,
        }

    def _deidentify_medical_patterns(
        self,
        text: str,
        preserve_medical_terms: bool,
    ) -> Dict[str, Any]:
        """De-identify medical-specific patterns.

        Args:
            text: Input text
            preserve_medical_terms: Whether to preserve medical terminology

        Returns:
            Dictionary with de-identified text and entities
        """
        deidentified_text = text
        entities = []
        
        for pattern_name, pattern in self.medical_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    "type": pattern_name,
                    "start": match.start(),
                    "end": match.end(),
                    "text": match.group(),
                    "confidence": 1.0,
                })
                
                # Replace with placeholder
                placeholder = f"[{pattern_name.upper()}]"
                deidentified_text = deidentified_text.replace(match.group(), placeholder)
        
        return {
            "text": deidentified_text,
            "entities": entities,
        }

    def check_phi_content(self, text: str) -> Dict[str, Any]:
        """Check if text contains PHI (Protected Health Information).

        Args:
            text: Input text to check

        Returns:
            Dictionary with PHI detection results
        """
        phi_detected = False
        phi_types = set()
        
        # Check for common PHI patterns
        for pattern_name, pattern in self.medical_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                phi_detected = True
                phi_types.add(pattern_name)
        
        # Check for medical identifiers
        text_lower = text.lower()
        for identifier in self.medical_identifiers:
            if identifier in text_lower:
                phi_detected = True
                phi_types.add("medical_identifier")
        
        return {
            "phi_detected": phi_detected,
            "phi_types": list(phi_types),
            "risk_level": self._assess_risk_level(phi_types),
        }

    def _assess_risk_level(self, phi_types: Set[str]) -> str:
        """Assess risk level based on PHI types detected.

        Args:
            phi_types: Set of detected PHI types

        Returns:
            Risk level string
        """
        high_risk_types = {"ssn", "patient_id", "mrn"}
        medium_risk_types = {"phone", "email", "date"}
        
        if any(phi_type in high_risk_types for phi_type in phi_types):
            return "HIGH"
        elif any(phi_type in medium_risk_types for phi_type in phi_types):
            return "MEDIUM"
        elif phi_types:
            return "LOW"
        else:
            return "NONE"

    def create_deidentification_report(
        self,
        deidentification_results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
    ) -> str:
        """Create a de-identification report.

        Args:
            deidentification_results: List of de-identification results
            output_path: Path to save report (optional)

        Returns:
            Formatted report string
        """
        report_lines = [
            "=" * 60,
            "MEDICAL SPEECH DE-IDENTIFICATION REPORT",
            "=" * 60,
            "",
        ]
        
        total_samples = len(deidentification_results)
        phi_detected_count = sum(
            1 for result in deidentification_results
            if result["deidentification_applied"]
        )
        
        report_lines.extend([
            f"Total samples processed: {total_samples}",
            f"Samples with PHI detected: {phi_detected_count}",
            f"PHI detection rate: {phi_detected_count/total_samples*100:.1f}%",
            "",
        ])
        
        # Entity type statistics
        entity_counts = {}
        for result in deidentification_results:
            for entity in result["identified_entities"]:
                entity_type = entity["type"]
                entity_counts[entity_type] = entity_counts.get(entity_type, 0) + 1
        
        if entity_counts:
            report_lines.extend([
                "ENTITY TYPE STATISTICS:",
            ])
            for entity_type, count in sorted(entity_counts.items()):
                report_lines.append(f"  {entity_type}: {count}")
            report_lines.append("")
        
        # Risk assessment
        risk_levels = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
        for result in deidentification_results:
            phi_check = self.check_phi_content(result["original_text"])
            risk_level = phi_check["risk_level"]
            risk_levels[risk_level] += 1
        
        report_lines.extend([
            "RISK LEVEL DISTRIBUTION:",
            f"  HIGH: {risk_levels['HIGH']} ({risk_levels['HIGH']/total_samples*100:.1f}%)",
            f"  MEDIUM: {risk_levels['MEDIUM']} ({risk_levels['MEDIUM']/total_samples*100:.1f}%)",
            f"  LOW: {risk_levels['LOW']} ({risk_levels['LOW']/total_samples*100:.1f}%)",
            f"  NONE: {risk_levels['NONE']} ({risk_levels['NONE']/total_samples*100:.1f}%)",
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
            logger.info(f"De-identification report saved to: {output_path}")
        
        return report


class PrivacyCompliance:
    """Privacy compliance utilities for medical speech recognition."""

    def __init__(self) -> None:
        """Initialize privacy compliance checker."""
        self.hipaa_requirements = {
            "administrative_safeguards": [
                "security_officer_assigned",
                "workforce_training",
                "access_management",
                "incident_procedures",
            ],
            "physical_safeguards": [
                "facility_access_controls",
                "workstation_use",
                "device_controls",
                "media_controls",
            ],
            "technical_safeguards": [
                "access_control",
                "audit_controls",
                "integrity_controls",
                "transmission_security",
            ],
        }

    def check_hipaa_compliance(
        self,
        system_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Check HIPAA compliance of the system.

        Args:
            system_config: System configuration dictionary

        Returns:
            Dictionary with compliance check results
        """
        compliance_results = {
            "overall_compliance": False,
            "administrative_safeguards": {},
            "physical_safeguards": {},
            "technical_safeguards": {},
            "recommendations": [],
        }
        
        # Check administrative safeguards
        admin_compliance = self._check_administrative_safeguards(system_config)
        compliance_results["administrative_safeguards"] = admin_compliance
        
        # Check physical safeguards
        physical_compliance = self._check_physical_safeguards(system_config)
        compliance_results["physical_safeguards"] = physical_compliance
        
        # Check technical safeguards
        technical_compliance = self._check_technical_safeguards(system_config)
        compliance_results["technical_safeguards"] = technical_compliance
        
        # Determine overall compliance
        all_compliant = (
            admin_compliance["compliant"] and
            physical_compliance["compliant"] and
            technical_compliance["compliant"]
        )
        compliance_results["overall_compliance"] = all_compliant
        
        # Generate recommendations
        compliance_results["recommendations"] = self._generate_recommendations(
            admin_compliance, physical_compliance, technical_compliance
        )
        
        return compliance_results

    def _check_administrative_safeguards(
        self,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Check administrative safeguards compliance.

        Args:
            config: System configuration

        Returns:
            Administrative safeguards compliance results
        """
        requirements = self.hipaa_requirements["administrative_safeguards"]
        compliance = {}
        
        for requirement in requirements:
            compliance[requirement] = config.get(requirement, False)
        
        return {
            "compliant": all(compliance.values()),
            "details": compliance,
            "missing": [req for req, status in compliance.items() if not status],
        }

    def _check_physical_safeguards(
        self,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Check physical safeguards compliance.

        Args:
            config: System configuration

        Returns:
            Physical safeguards compliance results
        """
        requirements = self.hipaa_requirements["physical_safeguards"]
        compliance = {}
        
        for requirement in requirements:
            compliance[requirement] = config.get(requirement, False)
        
        return {
            "compliant": all(compliance.values()),
            "details": compliance,
            "missing": [req for req, status in compliance.items() if not status],
        }

    def _check_technical_safeguards(
        self,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Check technical safeguards compliance.

        Args:
            config: System configuration

        Returns:
            Technical safeguards compliance results
        """
        requirements = self.hipaa_requirements["technical_safeguards"]
        compliance = {}
        
        for requirement in requirements:
            compliance[requirement] = config.get(requirement, False)
        
        return {
            "compliant": all(compliance.values()),
            "details": compliance,
            "missing": [req for req, status in compliance.items() if not status],
        }

    def _generate_recommendations(
        self,
        admin_compliance: Dict[str, Any],
        physical_compliance: Dict[str, Any],
        technical_compliance: Dict[str, Any],
    ) -> List[str]:
        """Generate compliance recommendations.

        Args:
            admin_compliance: Administrative safeguards results
            physical_compliance: Physical safeguards results
            technical_compliance: Technical safeguards results

        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Administrative recommendations
        for missing in admin_compliance["missing"]:
            recommendations.append(
                f"Implement administrative safeguard: {missing.replace('_', ' ').title()}"
            )
        
        # Physical recommendations
        for missing in physical_compliance["missing"]:
            recommendations.append(
                f"Implement physical safeguard: {missing.replace('_', ' ').title()}"
            )
        
        # Technical recommendations
        for missing in technical_compliance["missing"]:
            recommendations.append(
                f"Implement technical safeguard: {missing.replace('_', ' ').title()}"
            )
        
        return recommendations
