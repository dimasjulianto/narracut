"""
NarraCut Studio — Authentic Apple Design System (apple-DESIGN.md)
- Colors: Action Blue (#0066cc), Focus (#0071e3), Sky Link (#2997ff), Ink (#1d1d1f),
  Pure White (#ffffff), Parchment (#f5f5f7), Pearl (#fafafc), Dark Tiles (#272729 / #2a2a2c / #000000).
- Zero decorative gradients. Zero shadows on cards/buttons/text (product/media shadow only).
- Typography: SF Pro Display / SF Pro Text / system-ui / Inter (ss03), weights 300/400/600/700 ONLY (never 500),
  17px body copy (1.47 leading, -0.374px tracking), tight display headlines.
- Shapes: 9999px pills for CTAs/search/chips, 18px store-utility cards, 8px dark utility buttons, scale(0.95) press.
"""
import streamlit as st

_APPLE_CSS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">'
    "<style>"
    ":root{"
    "--a-blue:#0066cc;--a-blue-focus:#0071e3;--a-blue-dark:#2997ff;"
    "--a-ink:#1d1d1f;--a-ink-80:#333333;--a-ink-48:#7a7a7a;"
    "--a-on-dark:#ffffff;--a-muted-dark:#cccccc;"
    "--a-div-soft:#f0f0f0;--a-hair:#e0e0e0;--a-chip:rgba(210,210,215,.64);"
    "--a-white:#ffffff;--a-parchment:#f5f5f7;--a-pearl:#fafafc;"
    "--a-tile1:#272729;--a-tile2:#2a2a2c;--a-tile3:#252527;--a-black:#000000;"
    "--a-font:'SF Pro Display','SF Pro Text',system-ui,-apple-system,BlinkMacSystemFont,'Inter',sans-serif;"
    "--a-r-sm:8px;--a-r-md:11px;--a-r-lg:18px;--a-r-pill:9999px;"
    "--a-media-shadow:3px 5px 30px 0 rgba(0,0,0,.22)}"
    "html,body,.stApp,[data-testid='stAppViewContainer'],[data-testid='stMain']{font-family:var(--a-font)!important;font-feature-settings:'ss03';background:var(--a-parchment)!important;color:var(--a-ink)!important;font-size:17px;font-weight:400;line-height:1.44;letter-spacing:-.374px;-webkit-font-smoothing:antialiased;overflow-x:hidden!important}"
    "header[data-testid='stHeader'],section[data-testid='stSidebar'],[data-testid='collapsedControl'],#MainMenu,footer,[data-testid='stDeployButton'],[data-testid='stAppDeployButton'],.stAppDeployButton,[data-testid='stStatusWidget']{display:none!important}"
    "[data-testid='stMainBlockContainer'],.main .block-container{padding:0 24px 80px!important;max-width:1280px!important;margin:0 auto!important}"
    "[data-testid='stMainBlockContainer']>[data-testid='stVerticalBlock']{gap:0.75rem!important}"
    # Full-bleed Apple Global Nav (#000000, 44px)
    ".a-global-nav{background:var(--a-black);color:var(--a-on-dark);height:44px;margin:0 -50vw 0 calc(-50vw + 50%);width:100vw;display:flex;align-items:center;justify-content:center;padding:0 24px;box-sizing:border-box}"
    ".a-global-inner{width:100%;max-width:1232px;display:flex;align-items:center;justify-content:space-between;font-size:12px;font-weight:400;line-height:1;letter-spacing:-.12px}"
    ".a-global-brand{display:inline-flex;align-items:center;gap:10px;color:var(--a-on-dark);font-weight:600;font-size:13px;letter-spacing:-.15px}"
    ".a-global-meta{display:inline-flex;align-items:center;gap:20px;color:var(--a-muted-dark)}"
    ".a-dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:6px}"
    # Frosted Sub-Nav (#f5f5f7 80% + saturate/blur, 52px)
    ".a-subnav{position:sticky;top:0;z-index:50;background:rgba(245,245,247,.82);backdrop-filter:saturate(180%) blur(20px);-webkit-backdrop-filter:saturate(180%) blur(20px);border-bottom:1px solid rgba(0,0,0,.08);margin:0 -50vw 28px calc(-50vw + 50%);width:100vw;padding:10px 24px;box-sizing:border-box}"
    ".a-subnav-inner{width:100%;max-width:1232px;margin:0 auto;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}"
    ".a-subnav-title{font-size:21px;font-weight:600;line-height:1.19;letter-spacing:.231px;color:var(--a-ink)}"
    ".a-subnav-meta{font-size:14px;font-weight:400;line-height:1.29;letter-spacing:-.224px;color:var(--a-ink-48)}"
    # Typography Hierarchy
    ".a-hero{text-align:center!important;padding:56px 16px 32px}"
    ".a-hero-h1,h1.a-hero-h1{font-size:52px!important;font-weight:600!important;line-height:1.07!important;letter-spacing:-.35px!important;color:var(--a-ink)!important;margin:0 auto 12px!important;text-align:center!important}"
    ".a-hero-lead,p.a-hero-lead{font-size:24px!important;font-weight:300!important;line-height:1.42!important;letter-spacing:0!important;color:var(--a-ink-80)!important;max-width:680px!important;margin:0 auto!important;text-align:center!important}"
    ".a-tile-h2{font-size:34px;font-weight:600;line-height:1.15;letter-spacing:-.374px;color:var(--a-ink);margin:0 0 6px}"
    ".a-tile-sub{font-size:17px;font-weight:400;line-height:1.47;letter-spacing:-.374px;color:var(--a-ink-48);margin:0 0 24px}"
    ".a-sec-h3{font-size:21px;font-weight:600;line-height:1.19;letter-spacing:.2px;color:var(--a-ink);margin:24px 0 6px}"
    ".a-sec-cap{font-size:14px;font-weight:400;line-height:1.43;letter-spacing:-.224px;color:var(--a-ink-48);margin:0 0 16px}"
    # Store Utility Card (#ffffff, 1px hairline, 18px radius, NO shadow)
    "[data-testid='stMain'] [data-testid='stVerticalBlockBorderWrapper'],[data-testid='stMain'] div[data-testid='stLayoutWrapper']>div[style*='border']{background:var(--a-white)!important;border:1px solid var(--a-hair)!important;border-radius:var(--a-r-lg)!important;box-shadow:none!important;padding:22px 24px!important}"
    # Apple Dark Tile (#272729, NO shadow, NO gradient)
    ".a-dark-tile{background:var(--a-tile1);color:var(--a-on-dark);border-radius:var(--a-r-lg);padding:32px 32px;margin:20px 0}"
    ".a-dark-eyebrow{font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--a-blue-dark);margin-bottom:6px}"
    ".a-dark-title{font-size:28px;font-weight:600;line-height:1.14;letter-spacing:-.28px;color:var(--a-on-dark);margin:0 0 8px}"
    ".a-dark-sub{font-size:17px;font-weight:400;line-height:1.47;letter-spacing:-.374px;color:var(--a-muted-dark);margin:0}"
    # Cover Media Preview (the ONLY element carrying Apple product shadow)
    ".a-cover-wrap{background:var(--a-parchment);border-radius:12px;padding:14px;margin-bottom:16px;display:flex;align-items:center;justify-content:center;height:164px!important;min-height:164px!important;max-height:164px!important;box-sizing:border-box!important;overflow:hidden}"
    ".a-cover-img{max-width:100%;max-height:134px;object-fit:cover;border-radius:var(--a-r-sm);box-shadow:var(--a-media-shadow);display:block}"
    ".a-cover-empty{font-size:14px;font-weight:400;color:var(--a-ink-48);letter-spacing:-.224px}"
    ".a-card-title{font-size:17px;font-weight:600;line-height:1.24;letter-spacing:-.374px;color:var(--a-ink);min-height:42px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;margin-bottom:4px}"
    ".a-card-meta{font-size:14px;font-weight:400;line-height:1.43;letter-spacing:-.224px;color:var(--a-ink-48);margin-bottom:14px}"
    # Status Pills
    ".a-pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;line-height:1;letter-spacing:-.12px;padding:6px 12px;border-radius:var(--a-r-pill);white-space:nowrap}"
    ".a-pill-blue{background:rgba(0,102,204,.1);color:var(--a-blue)}"
    ".a-pill-dark{background:var(--a-ink);color:var(--a-on-dark)}"
    ".a-pill-muted{background:var(--a-parchment);color:var(--a-ink-48);border:1px solid var(--a-hair)}"
    # Quiet Notice Bar
    ".a-notice{background:var(--a-white);border:1px solid var(--a-hair);border-radius:var(--a-r-lg);padding:14px 20px;font-size:14px;line-height:1.43;letter-spacing:-.224px;color:var(--a-ink);margin:12px 0}"
    ".a-notice-blue{border-color:var(--a-blue);background:rgba(0,102,204,.04)}"
    # Buttons
    ".stButton>button,.stDownloadButton>button,[data-testid='stPopover']>div>button{font-family:var(--a-font)!important;font-size:14px!important;font-weight:400!important;line-height:1.29!important;letter-spacing:-.224px!important;border-radius:var(--a-r-pill)!important;min-height:40px!important;padding:9px 20px!important;box-shadow:none!important;transition:transform .12s cubic-bezier(.2,0,0,1),background .15s ease,border-color .15s ease!important}"
    ".stButton>button:active,.stDownloadButton>button:active,[data-testid='stPopover']>div>button:active{transform:scale(.95)!important}"
    ".stButton>button:focus-visible,.stDownloadButton>button:focus-visible{outline:2px solid var(--a-blue-focus)!important;outline-offset:2px!important}"
    ".stButton>button[kind='primary'],.stDownloadButton>button[kind='primary']{background:var(--a-blue)!important;color:var(--a-on-dark)!important;border:1px solid var(--a-blue)!important}"
    ".stButton>button[kind='primary']:hover,.stDownloadButton>button[kind='primary']:hover{background:var(--a-blue-focus)!important;border-color:var(--a-blue-focus)!important}"
    ".stButton>button[kind='secondary'],.stDownloadButton>button[kind='secondary'],[data-testid='stPopover']>div>button{background:var(--a-white)!important;color:var(--a-blue)!important;border:1px solid var(--a-hair)!important}"
    ".stButton>button[kind='secondary']:hover,.stDownloadButton>button[kind='secondary']:hover,[data-testid='stPopover']>div>button:hover{border-color:var(--a-blue)!important;background:var(--a-pearl)!important}"
    # Inputs & Search
    "div[data-baseweb='input']>div,div[data-baseweb='select']>div{border-radius:var(--a-r-pill)!important;border:1px solid rgba(0,0,0,.12)!important;background:var(--a-white)!important;min-height:42px!important;padding:0 8px!important;box-shadow:none!important;font-family:var(--a-font)!important;font-size:15px!important}"
    "textarea{border-radius:14px!important;border:1px solid rgba(0,0,0,.12)!important;background:var(--a-white)!important;font-family:var(--a-font)!important;font-size:15px!important}"
    "div[data-baseweb='input']:focus-within>div,div[data-baseweb='select']:focus-within>div,textarea:focus{border:2px solid var(--a-blue-focus)!important;box-shadow:none!important}"
    # Tabs
    "div[data-baseweb='tab-list']{gap:8px!important;border-bottom:1px solid var(--a-hair)!important;margin-bottom:20px!important}"
    "button[data-baseweb='tab']{font-family:var(--a-font)!important;font-weight:600!important;font-size:14px!important;letter-spacing:-.224px!important;color:var(--a-ink-48)!important;padding:10px 16px!important}"
    "button[data-baseweb='tab'][aria-selected='true']{color:var(--a-ink)!important;border-bottom-color:var(--a-ink)!important}"
    # File Uploader & Expanders
    "section[data-testid='stFileUploaderDropzone']{border:1px dashed var(--a-hair)!important;border-radius:var(--a-r-lg)!important;background:var(--a-pearl)!important;padding:20px!important}"
    "details[data-testid='stExpander']{border:1px solid var(--a-hair)!important;border-radius:var(--a-r-lg)!important;background:var(--a-white)!important;box-shadow:none!important}"
    "[data-testid='stDataFrame'],[data-testid='stDataEditor']{border:1px solid var(--a-hair)!important;border-radius:14px!important;box-shadow:none!important}"
    # Cinema Black Video Frame (#000000)
    ".a-cinema{background:var(--a-black);border-radius:var(--a-r-lg);padding:16px;margin:12px 0}"
    "video{width:100%!important;border-radius:10px!important;background:#000!important}"
    "audio{width:100%!important;height:40px!important}"
    # Live Progress Tile
    "@keyframes apulse{0%,100%{opacity:1}50%{opacity:.35}}"
    ".a-pulse{animation:apulse 1.4s ease-in-out infinite}"
    ".a-prog{background:var(--a-tile1);color:var(--a-on-dark);border-radius:var(--a-r-lg);padding:20px 24px;margin:16px 0;border:1px solid rgba(255,255,255,.08)}"
    ".a-prog-err{border-color:#ff453a!important;background:#2c1d1e!important}"
    ".a-prog-top{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;font-size:14px;flex-wrap:wrap}"
    ".a-prog-steps{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}"
    ".a-prog-step{font-size:11px;font-weight:600;padding:4px 10px;border-radius:9999px;background:rgba(255,255,255,.08);color:rgba(255,255,255,.55);letter-spacing:-.05px}"
    ".a-prog-step-done{background:rgba(48,209,88,.18);color:#30d158}"
    ".a-prog-step-act{background:rgba(41,151,255,.22);color:#5ac8fa;border:1px solid rgba(41,151,255,.45)}"
    ".a-prog-step-err{background:rgba(255,69,58,.22);color:#ff6961;border:1px solid rgba(255,69,58,.5)}"
    ".a-prog-bar{height:7px;background:rgba(255,255,255,.16);border-radius:var(--a-r-pill);overflow:hidden}"
    ".a-prog-fill{height:100%;background:var(--a-blue-dark);border-radius:var(--a-r-pill);transition:width .2s ease}"
    ".a-prog-fill-ok{background:#30d158!important}"
    ".a-prog-fill-err{background:#ff453a!important}"
    ".a-prog-log{font-size:13px;color:var(--a-on-dark);margin-top:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
    ".a-prog-hist{margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,.08);font-size:11.5px;color:rgba(255,255,255,.58);line-height:1.45}"
    "@media(max-width:834px){.a-hero-h1{font-size:34px}.a-hero-lead{font-size:19px}.a-tile-h2{font-size:28px}[data-testid='stMainBlockContainer']{padding:0 16px 56px!important}}"
    "</style>"
)


def inject_design_system() -> None:
    st.markdown(_APPLE_CSS, unsafe_allow_html=True)
