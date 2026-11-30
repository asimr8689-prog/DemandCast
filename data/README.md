# Dataset note — this data is synthetic

`demand_history.csv` is **generated, not real**, by `generate_dataset.py`.
No internet access was available in the environment this project was built
in, so a real public retail-demand dataset (e.g. Kaggle's "Store Item Demand
Forecasting Challenge" or the M5 competition dataset) could not be
downloaded. See the main `README.md` §2 for the full rationale and
limitations.

## Shape

10,950 rows = 5 products x 3 stores x 730 days (2 years) of daily history.

| Column | Description |
|---|---|
| `date` | Calendar date (daily grain) |
| `product_id` | One of 5 SKUs (`SKU-A101` … `SKU-E505`) |
| `store_id` | One of 3 stores (`STORE-01` … `STORE-03`) |
| `category` | `electronics`, `apparel`, or `grocery` |
| `price` | Daily unit price (includes a slow random walk + promo discounts) |
| `promo_flag` | 1 on days the SKU/store combination is on promotion |
| `stockout_flag` | 1 on days actual sales were suppressed by a stockout |
| `units_sold` | Target variable: units sold that day |

## Signal built into the generator (so there is real structure to learn)

- **Trend**: each product has its own yearly growth/decline rate.
- **Weekly seasonality**: weekend uplift, strongest for grocery.
- **Yearly seasonality**: smooth sinusoidal seasonal curve, phase/amplitude
  varies by category.
- **Holiday effects**: fixed-date spikes/dips (Black Friday, Christmas,
  Thanksgiving, Independence Day, etc.), category-specific — e.g. Black
  Friday triples electronics demand but has no special grocery effect.
- **Promotions**: ~4% of days are promotion blocks (3–5 days) with a price
  cut and an extra demand lift.
- **Price elasticity**: demand responds to price changes relative to each
  product's base price, with a product-specific elasticity coefficient.
- **Store multiplier**: stores differ in overall traffic (`STORE-01` busiest,
  `STORE-03` quietest).
- **Realistic noise and stockouts**: Poisson-distributed count noise around
  the expected demand (not Gaussian — units sold is a non-negative count),
  plus ~1.5% of days randomly zeroed out to simulate stockouts, which the
  pipeline must not blindly trust as "true" low demand.

Regenerate at any time with a fixed seed for reproducibility:

```bash
python data/generate_dataset.py
```
