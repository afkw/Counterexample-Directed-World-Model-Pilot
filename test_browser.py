from playwright.sync_api import sync_playwright
import time

def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=False)
        page = browser.new_page()

        page.goto("http://127.0.0.1:5000")

        page.fill("#amount", "80")
        page.check("#verified")
        page.uncheck("#frozen")
        page.click("#submit-transaction")

        result = page.locator("#result").inner_text()
        print(f"Observed result: {result}")

        browser.close()


if __name__ == "__main__":
    main()