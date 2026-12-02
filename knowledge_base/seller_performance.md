# OlistIQ Seller Performance Standards (Illustrative)

> **⚠️ NOTE: This is an illustrative project-created policy document for the OlistIQ AI demo. It does not represent official Olist policies.**

## Performance Metrics Overview

### Core Metrics (Weighted Score)
| Metric | Weight | Target | Measurement Period |
|--------|--------|--------|-------------------|
| **On-Time Shipping Rate** | 30% | ≥ 95% | Rolling 30 days |
| **Order Defect Rate** | 25% | ≤ 1% | Rolling 60 days |
| **Customer Response Time** | 20% | ≤ 12 hours | Rolling 30 days |
| **Cancellation Rate** | 15% | ≤ 2% | Rolling 30 days |
| **Return Dissatisfaction Rate** | 10% | ≤ 5% | Rolling 90 days |

### Metric Definitions

#### On-Time Shipping Rate (OTS)
```
OTS = (Orders shipped by promised date) / (Total orders) × 100
```
- **Promised date**: `order_approved_at` + 1 business day (standard) / same day (express)
- **Excluded**: Orders cancelled by buyer, force majeure, carrier delays beyond seller control
- **Penalty**: < 95% → warning; < 90% → suspension risk

#### Order Defect Rate (ODR)
```
ODR = (Defective orders) / (Total orders) × 100
```
**Defective order** = Any order with:
- Negative review (1-2 stars) citing product/seller issue
- A-to-Z claim granted to buyer
- Chargeback received
- Return due to "not as described" or "defective"
- Cancellation by seller (out of stock)

#### Customer Response Time (CRT)
```
CRT = Median time from buyer message to seller response
```
- **Business hours only**: 9am-6pm BRT, weekdays
- **Auto-responses don't count**: Must be human response
- **Weekend messages**: Timer starts Monday 9am

#### Cancellation Rate (CR)
```
CR = (Seller-cancelled orders) / (Total orders) × 100
```
- **Excluded**: Buyer-requested cancellations, fraud cancellations
- **Common reasons**: Out of stock, pricing error, can't fulfill customization

#### Return Dissatisfaction Rate (RDR)
```
RDR = (Returns with negative feedback) / (Total returns) × 100
```
- **Negative feedback**: Return reason "poor quality", "not as described", "defective"
- **Excluded**: Buyer's remorse, size/fit, changed mind

## Performance Tiers

### 🥇 Platinum (Top 5%)
- **Score**: ≥ 98/100
- **Benefits**:
  - Featured in "Top Sellers" carousel
  - Priority buyer support routing
  - 0.5% lower platform fee
  - Early access to new features
  - Dedicated account manager
  - Express payout (daily vs weekly)

### 🥈 Gold (Top 15%)
- **Score**: 90-97
- **Benefits**:
  - "Trusted Seller" badge
  - Reduced platform fee (0.25% off)
  - Priority listing in search
  - Weekly payout option

### 🥉 Silver (Top 40%)
- **Score**: 75-89
- **Benefits**:
  - Standard platform fee
  - Standard payout (weekly)
  - Access to seller tools

### ⚪ Bronze (Meeting Minimums)
- **Score**: 60-74
- **Status**: Active but monitored
- **Requirements**: Monthly performance review

### 🔴 At Risk (Below Minimums)
- **Score**: < 60
- **Consequences**:
  - Search ranking penalty
  - Listing quality review required
  - Weekly check-ins with support
  - 30-day improvement plan

### ⚫ Suspended
- **Trigger**: Score < 40 for 14 consecutive days OR critical violation
- **Reinstatement**: Root cause analysis + corrective action plan + 30-day probation

## Improvement Programs

### Seller Coaching (Bronze → Silver)
- **Duration**: 60 days
- **Components**:
  - Dedicated performance specialist
  - Weekly metric review calls
  - Customized action plan
  - Access to "Seller Academy" courses
  - Peer mentor (Gold/Platinum seller)

### Fast Track (Silver → Gold)
- **Duration**: 90 days
- **Requirements**:
  - OTS ≥ 97% for 60 days
  - ODR ≤ 0.5% for 60 days
  - CRT ≤ 6 hours for 30 days
- **Reward**: Gold benefits immediately upon qualification

### Elite Path (Gold → Platinum)
- **By invitation only**
- **Requirements**:
  - Consistent Gold for 6+ months
  - Revenue > R$ 100K/month
  - Innovation adoption (new features, programs)
  - Community contribution (forums, webinars, beta testing)

## Critical Violations (Immediate Action)

| Violation | First Offense | Repeat Offense |
|-----------|---------------|----------------|
| Counterfeit sales | Permanent suspension | N/A |
| Selling prohibited items | 30-day suspension | Permanent |
| Fake tracking numbers | 14-day suspension | 60-day suspension |
| Review manipulation | 30-day suspension | Permanent |
| Buyer data misuse | Permanent suspension | N/A |
| Price gouging (emergencies) | 14-day suspension | 60-day suspension |
| Shipping empty boxes | 30-day suspension | Permanent |

## Appeals Process

### Performance-Based Suspension Appeal
1. **Submit appeal**: Within 7 days of notification
2. **Root cause analysis**: Required (template provided)
3. **Corrective action plan**: Specific, measurable, time-bound
4. **Review**: By Seller Performance Team (3-5 business days)
5. **Outcome**: 
   - **Approved**: Reinstatement with 30-day probation
   - **Denied**: Final decision, can reapply after 90 days

### Critical Violation Appeal
- **Only for**: Mistaken identity, factual error in evidence
- **Not for**: "Didn't know policy," "First time," "Small quantity"
- **Timeline**: 48 hours to submit
- **Review**: By Trust & Safety Committee (5 business days)

## Monitoring & Reporting

### Seller Dashboard
- **Real-time metrics**: Updated hourly
- **Trend charts**: 7/30/90 day views
- **Benchmarking**: vs. category average, vs. top 10%
- **Alerts**: Email + in-app when metric crosses threshold

### Weekly Performance Digest
- **Sent**: Every Monday 9am BRT
- **Contains**:
  - Current tier and score
  - Metric changes vs. prior week
  - Top 3 improvement opportunities
  - Upcoming policy changes
  - Success stories from tier

### Monthly Business Review (Gold+)
- **With**: Account manager
- **Covers**:
  - Deep dive on each metric
  - Competitive analysis
  - Growth opportunities
  - Program enrollment recommendations

## Seasonal Adjustments

### Black Friday / Holiday Season (Nov 1 - Jan 15)
- **OTS target**: 92% (vs 95%) - acknowledges volume surge
- **CRT target**: 24 hours (vs 12) - acknowledges inquiry volume
- **CR allowance**: 3% (vs 2%) - acknowledges stock volatility
- **Suspension pause**: No new suspensions Dec 15 - Jan 15 (warnings still issued)

### Peak Sale Events
- **Pre-event**: Seller readiness checklist (2 weeks prior)
- **During**: Real-time monitoring, dedicated support line
- **Post-event**: Extended return window (45 days), relaxed metrics for 14 days

## Category-Specific Standards

| Category | OTS Target | ODR Target | Special Requirements |
|----------|------------|------------|---------------------|
| Electronics | 97% | 0.5% | Serial tracking, 1-year warranty |
| Fashion | 95% | 1% | Size charts required, free return label |
| Home & Kitchen | 95% | 1% | Assembly videos for complex items |
| Beauty & Health | 96% | 0.8% | ANVISA compliance, batch tracking |
| Sports & Outdoors | 95% | 1% | Safety certifications for equipment |
| Books & Media | 97% | 0.3% | ISBN verification, condition grading |

## Technology & Automation

### Auto-Shipping
- **Eligibility**: OTS ≥ 98% for 90 days, API integration
- **Benefit**: Automatic label generation, carrier assignment
- **Requirement**: Real-time inventory sync

### Smart Pricing
- **Eligibility**: Gold+, 100+ active SKUs
- **Feature**: AI-suggested prices based on competition, demand
- **Control**: Seller sets floor/ceiling, approves changes

### Inventory Forecasting
- **Data**: Sales velocity, seasonality, promotions, lead times
- **Alerts**: Stock-out risk (7 days), overstock (>90 days supply)
- **Integration**: Auto-PO to suppliers (beta)

## Compliance & Legal

### Brazilian Consumer Code (CDC) Alignment
- All policies comply with Law 8.078/1990
- Right to refund within 7 days (online purchases)
- Clear pricing, no hidden fees
- Prohibited: Abusive clauses, unilateral changes

### LGPD (Data Protection)
- Seller access to buyer data: Order fulfillment only
- Data retention: 5 years post-order (tax compliance)
- Buyer right to deletion: After legal retention period

### Tax Compliance
- **NF-e emission**: Mandatory for all B2C sales
- **ICMS/ST**: Seller responsible for correct calculation
- **Simples Nacional**: Verified monthly for eligible sellers