from django.test import SimpleTestCase

from .pricing import final_price


class PricingTests(SimpleTestCase):
    def test_applies_percentage_discount(self):
        self.assertEqual(final_price(100, 20), 80.0)

    def test_zero_discount_returns_original_price(self):
        self.assertEqual(final_price(100, 0), 100.0)
