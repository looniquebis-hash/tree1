# Набор данных

**Credit Card Fraud Detection 2026** – `credit_card_fraud_2026.csv`, 20 000 транзакций, 26 столбцов, 339 мошеннических (1,7 %).

* Источник: https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026
* Лицензия: CC0 (Public Domain).
* Данные полностью синтетические, сгенерированы автором набора; реальных клиентов и операций в них нет.

Сам файл в репозиторий не выкладывается. Как получить:

1. Скачать CSV со страницы набора данных.
2. Из корня репозитория выполнить `python src/download_data.py --variant V3 --source <путь к CSV>` –
   скрипт скопирует файл в `data/` и проверит его размер.

| Группа | Столбцы |
|---|---|
| Идентификатор (не используется) | `transaction_id` |
| Категориальные | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| Флаги (да/нет) | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |
| Числовые | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes` |
| Целевая | `is_fraud` (1 – мошенничество) |
