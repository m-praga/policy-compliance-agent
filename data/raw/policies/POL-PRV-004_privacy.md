---
policy_id: POL-PRV-004
title: Personal Data Protection and Information Handling Policy
version: "3.4"
status: active
owner: Data Governance & Privacy Office
approver: Data Protection Officer
effective_date: 2025-02-15
review_date: 2026-08-15
supersedes: POL-PRV-004 v3.3 (effective 2023-11-01)
classification: internal
jurisdiction: [SG, MY, AU, HK]
product_lines: [all]
regulatory_anchors: [SG PDPA 2012, MY PDPA 2010, AU Privacy Act 1988 APPs, HK PDPO]
---

## 1. Purpose and scope

This policy governs the collection, use, disclosure, retention, security and destruction of
personal data (including medical and claims information, which the agency treats as sensitive
throughout) across staff systems, shared drives, email, and third-party processors such as
loss adjusters, repair networks, telemarketing vendors and analytics providers.

## 2. Purpose limitation and disclosure

### Clause PRV-2.1 — Collection notice and purpose specification
**Severity class:** major
**Control type:** preventive
**Owner:** Product Governance
**Applies to:** all direct and intermediated collection channels

At or before collection, the customer must receive a collection notice stating the purposes of
collection and disclosure, the categories of third parties, and the contact point for
withdrawal of consent.

### Clause PRV-2.2 — Disclosure only for the notified purpose
**Severity class:** critical
**Control type:** preventive
**Owner:** All staff / Data Custodians
**Applies to:** all personal data, including claims files and medical reports

Personal data may be used or disclosed **only** for the purpose notified at collection, or a
directly related purpose the customer would reasonably expect, or another lawful basis recorded
on file. Using claims or medical information for marketing, product analytics, training
material, litigation support for a related party, or "friend of the family" courtesy checks is
a critical breach. Sharing a customer's medical report with a party who is not the customer,
their authorised representative, or a processor under a written data processing agreement is a
breach even where the recipient promises confidentiality.

Where disclosure to a new recipient is genuinely required, obtain fresh consent or record a
lawful-basis assessment signed by the DPO **before** the transfer.

**Evidence:** collection notice version shown to the customer, consent record or DPO lawful-basis
memo, DPA with the recipient, transmission log.

### Clause PRV-2.5 — Anonymisation and minimum necessary
**Severity class:** major
**Control type:** preventive
**Owner:** Data Custodians
**Applies to:** analytics, MI extracts, training datasets

Extracts for analytics or staff training must exclude direct identifiers and free-text narrative
capable of re-identifying an individual unless the DPO approves otherwise. "Aggregate" files that
still contain NRIC/passport numbers, policy numbers plus dates of birth are not anonymised.

## 3. Consent and access

### Clause PRV-3.1 — Consent must be recorded and withdrawable
**Severity class:** major
**Control type:** preventive
**Owner:** Customer Operations
**Applies to:** all consents (marketing, third-party disclosure, sensitive data)

Every consent must be recorded with the date, channel, wording version and scope. The agency
must be able to produce the consent record within 5 business days of a request. Where no consent
record exists, the disclosure is treated as unauthorised regardless of what the customer may
have been told verbally. Withdrawal of consent must take effect within 2 business days and must
be honoured in downstream systems, not only in the front-end preference flag.

### Clause PRV-3.3 — Data subject access and correction requests
**Severity class:** minor
**Control type:** detective
**Owner:** Privacy Desk
**Applies to:** all access/correction requests

Access requests must be answered within 30 calendar days or the customer must be informed of the
extension and reason within that window. Correction requests must be actioned within 14 calendar
days.

## 4. Security and breach management

### Clause PRV-4.1 — Encryption, access control and email handling
**Severity class:** major
**Control type:** preventive
**Owner:** Information Security
**Applies to:** all systems and endpoints

Personal data at rest must be encrypted; attachments containing personal data sent externally
must use the secure transfer portal or an encrypted channel; auto-complete of recipient addresses
must be disabled on shared mailboxes. Misdirected email containing more than one individual's
data is a notifiable incident candidate under PRV-4.3.

### Clause PRV-4.3 — Breach escalation within three calendar days
**Severity class:** critical
**Control type:** corrective
**Owner:** DPO
**Applies to:** all suspected data breaches

Suspected breaches must be reported to the DPO **within 24 hours** of discovery, assessed within
2 calendar days, and where notifiable, reported to the regulator and affected individuals
**within 3 calendar days** of the assessment. Deliberate delay to "confirm the facts first" is an
aggravating factor at audit. The escalation record must show discovery time, containment actions,
number of individuals, and the notification decision with reasons.

## 5. Retention and disposal

### Clause PRV-5.2 — Retention schedule adherence
**Severity class:** minor
**Control type:** detective
**Owner:** Records Management
**Applies to:** all records

Records must not be kept longer than the retention schedule allows, except where a litigation or
regulatory hold is documented. Claims files are retained 7 years from closure; complaint files
6 years; unsuccessful proposal files 2 years. Storage of personal data on unmanaged shared
drives, personal cloud folders or local exports is a retention and security breach at once.

### Clause PRV-5.4 — Processor (vendor) obligations
**Severity class:** major
**Control type:** preventive
**Owner:** Vendor Management
**Applies to:** all third-party processors

No personal data may be given to a processor without a written data processing agreement with
security, breach-notification and deletion obligations, and an annual assurance review. Onshore
processing is the default; offshore transfer requires a transfer assessment.
