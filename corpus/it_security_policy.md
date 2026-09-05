# Helix Systems — IT & Security Policy

## Account Security

All Helix accounts must use single sign-on (SSO) through the company identity
provider. Multi-factor authentication (MFA) is mandatory for every employee and
contractor; hardware security keys are required for anyone with production
access. Passwords for any system not behind SSO must be at least 14 characters
and are rotated every 180 days.

## VPN and Network Access

Access to internal systems from outside the office network requires the Helix
VPN. Split tunneling is disabled by default. Production databases are reachable
only from the `prod-admin` VPN profile, which is granted per request and expires
automatically after 8 hours.

## Data Classification

Helix classifies data into three tiers: Public, Internal, and Restricted.
Restricted data includes customer PII, credentials, and financial records.
Restricted data may never be copied to personal devices or pasted into
third-party tools that are not on the approved-vendors list.

## Security Incident Reporting

Any suspected security incident — phishing, lost device, credential exposure, or
unusual account activity — must be reported to security@helix.example within 1
hour of discovery. The Security team acknowledges reports within 30 minutes
during business hours and begins triage within 2 hours. Do not attempt to
investigate or remediate a suspected breach yourself; preserve evidence and wait
for Security. Failure to report a known incident is a policy violation.

## Device Management

All laptops must run the Helix MDM agent, which enforces disk encryption and
automatic screen lock after 5 minutes of inactivity. Lost or stolen devices must
be reported through the incident process above so they can be remotely wiped.
