# Helix Systems — On-Call Runbook

## Rotation

Engineering on-call rotates weekly, handing over on Mondays at 10:00. There is a
primary and a secondary responder.

## Severity and Response

A SEV1 is a full customer-facing outage: the primary acknowledges the page within
5 minutes and opens an incident channel. A SEV2 is a partial degradation and is
acknowledged within 15 minutes. SEV3 issues wait for business hours.

If the primary does not acknowledge, the page escalates to the secondary after 10
minutes and to the engineering manager after 20 minutes.

## Relation to Security Incidents

This runbook covers availability. Suspected breaches, phishing, and lost devices
follow the IT and Security Policy instead.

## After the Incident

A blameless post-incident review is written within 5 business days of every SEV1
and SEV2.
