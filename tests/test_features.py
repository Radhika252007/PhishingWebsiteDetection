import unittest

from src.features import (
    MODEL_FEATURES,
    _resolve_public_address,
    extract_features,
    normalize_url,
)
from src.prediction import interpret_prediction


class FeatureExtractionTests(unittest.TestCase):
    def test_extracts_dataset_compatible_special_character_features(self):
        features = extract_features("https://ziib-ch.net/", "")

        self.assertEqual(features["NoOfOtherSpecialCharsInURL"], 2.0)
        self.assertEqual(features["SpacialCharRatioInURL"], 0.1)

    def test_keeps_submitted_domain_when_page_html_is_from_redirect_target(self):
        features = extract_features(
            "https://ziib-ch.net/",
            "<html><head><title>Google</title></head></html>",
            redirect_count=1,
        )

        self.assertEqual(features["DomainTitleMatchScore"], 0.0)
        self.assertEqual(features["NoOfURLRedirect"], 1.0)

    def test_interprets_zero_as_phishing_and_uses_matching_probability(self):
        is_phishing, score = interpret_prediction(
            prediction=0,
            classes=[1, 0],
            probabilities=[0.1, 0.9],
        )

        self.assertTrue(is_phishing)
        self.assertEqual(score, 0.9)

        is_phishing, score = interpret_prediction(
            prediction=1,
            classes=[1, 0],
            probabilities=[0.9, 0.1],
        )

        self.assertFalse(is_phishing)
        self.assertEqual(score, 0.1)

    def test_extracts_url_and_html_features_in_model_order(self):
        url = "https://secure.example.com/login?user=1"
        html = """
        <html>
          <head>
            <title>Example Bank</title>
            <meta name="viewport" content="width=device-width">
            <meta name="description" content="Sign in">
            <link rel="icon" href="/favicon.ico">
          </head>
          <body>
            <form action="https://other.example.net/login">
              <input type="hidden" name="token">
              <input type="password">
              <button>Sign in</button>
            </form>
            <a href="/help">Help</a>
            <a href="">Empty</a>
          </body>
        </html>
        """

        features = extract_features(url, html, redirect_count=1, self_redirect_count=1)

        self.assertEqual(list(features), list(MODEL_FEATURES))
        self.assertEqual(features["IsHTTPS"], 1.0)
        self.assertEqual(features["NoOfDegitsInURL"], 1.0)
        self.assertEqual(features["HasTitle"], 1.0)
        self.assertEqual(features["DomainTitleMatchScore"], 100.0)
        self.assertEqual(features["HasFavicon"], 1.0)
        self.assertEqual(features["IsResponsive"], 1.0)
        self.assertEqual(features["HasSubmitButton"], 1.0)
        self.assertEqual(features["HasHiddenFields"], 1.0)
        self.assertEqual(features["HasPasswordField"], 1.0)
        self.assertEqual(features["HasExternalFormSubmit"], 1.0)
        self.assertEqual(features["NoOfSelfRef"], 1.0)
        self.assertEqual(features["NoOfEmptyRef"], 1.0)
        self.assertEqual(features["NoOfURLRedirect"], 1.0)

    def test_normalizes_missing_scheme_and_rejects_non_web_ports(self):
        self.assertEqual(normalize_url("example.com"), "https://example.com/")
        with self.assertRaises(ValueError):
            normalize_url("http://example.com:8080")

    def test_rejects_private_addresses_before_connecting(self):
        with self.assertRaises(ValueError):
            _resolve_public_address("127.0.0.1", 80)


if __name__ == "__main__":
    unittest.main()
