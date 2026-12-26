"""무료 사용자 관리. 공개 사이트에 올리는 자료를 잠그고, 허용한 사람의 전용 링크(코드)로만 열리게 합니다.

- 사람 목록은 텔레그램 토큰으로 잠근 파일(access/members.bin)에만 둡니다. 저장소가 공개라도 이름과 코드는 보이지 않습니다.
- 스캔이 자료를 올릴 때마다 새 열쇠로 자료를 잠그고, 그 열쇠를 허용한 사람마다 각자의 코드로 한 번 더 잠가 keys.json에 둡니다.
  차단한 사람 몫은 만들지 않으므로 다음 갱신부터 새 자료를 열 수 없습니다.
- 관리는 내 텔레그램 톡방에서 봇에게 명령으로 합니다(보유 종목 알림이 봇 메시지를 읽을 때 함께 처리).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ENABLED = False      # 잠금 스위치. 지금은 지인들에게 자유롭게 써 보게 하려고 꺼 둠. True로 바꾸면 다음 스캔부터 잠기고, 예전 링크·사람 목록(members.bin)이 그대로 다시 쓰임
ROOT = Path(__file__).resolve().parent.parent
MEMBERS = ROOT / "access" / "members.bin"
LOCKED = ("data.json", "charts.json", "news.json")         # 잠그는 자료. 회사 정보(firm)는 저장소에 공개로 있어 그대로 둠
PLAIN = ("version.json", "bot.json", "us.json", "digest.json", "ustheme.json")                       # 잠그지 않는 작은 파일(새 버전 확인용)
SITE_URL = "https://imchrisljy2000.github.io/Korea-Stock-Scanner/"
KST = timezone(timedelta(hours=9))
NAME = re.compile(r"^[0-9A-Za-z가-힣_. -]{1,20}$")


def _h(t: str) -> bytes:
    return hashlib.sha256(t.encode()).digest()


def slot(code: str) -> str:
    """keys.json에서 그 사람 몫을 찾는 이름. 코드 자체는 드러나지 않습니다."""
    return hashlib.sha256(("koscan-id|" + code).encode()).hexdigest()[:16]


def kek(code: str) -> bytes:
    return _h("koscan|" + code)


def server_key(token: str | None = None) -> bytes:
    return _h("koscan-server|" + (token or os.environ["TELEGRAM_TOKEN"]))


def seal(key: bytes, data: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    iv = os.urandom(12)
    return iv + AESGCM(key).encrypt(iv, data, None)


def unseal(key: bytes, blob: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    return AESGCM(key).decrypt(blob[:12], blob[12:], None)


def new_code() -> str:
    return secrets.token_urlsafe(12)


def link(code: str, site: str | None = None) -> str:
    return (site or os.getenv("SITE_URL") or SITE_URL).rstrip("/") + "/#k=" + code


# ---------- 사람 목록 ----------

def load(token: str | None = None) -> dict | None:
    """사람 목록. 아직 만들지 않았으면 None. 토큰이 바뀌어 열 수 없으면 오류(자료를 열어 두지 않도록)."""
    if not MEMBERS.exists():
        return None
    return json.loads(unseal(server_key(token), MEMBERS.read_bytes()))


def save(m: dict, token: str | None = None) -> None:
    MEMBERS.parent.mkdir(parents=True, exist_ok=True)
    MEMBERS.write_bytes(seal(server_key(token), json.dumps(m, ensure_ascii=False).encode()))


def start(token: str | None = None) -> dict:
    m = dict(owner=new_code(), people=[])
    save(m, token)
    return m


def codes(m: dict) -> list[str]:
    """지금 열 수 있는 코드: 관리자 + 차단하지 않은 사람."""
    return [m["owner"]] + [p["code"] for p in m["people"] if p.get("on")]


def find(m: dict, name: str) -> dict | None:
    return next((p for p in m["people"] if p["name"] == name), None)


# ---------- 자료 잠그기 ----------

def wrap(k: bytes, cs: list[str], token: str | None = None) -> dict:
    out = {slot(c): base64.b64encode(seal(kek(c), k)).decode() for c in cs}
    out["srv"] = base64.b64encode(seal(server_key(token), k)).decode()      # 서버(워크플로)가 다시 열 때 쓰는 몫
    return out


def content_key(keys: dict, token: str | None = None, code: str | None = None) -> bytes:
    w = keys["k"][slot(code)] if code else keys["k"]["srv"]
    return unseal(kek(code) if code else server_key(token), base64.b64decode(w))


def pack(src: Path, dst: Path, token: str | None = None) -> bool:
    """site(평문) → dst(공개용). 사람 목록이 있으면 자료를 잠그고 평문은 빼며, 아직 없으면 그대로 복사합니다(설정 전)."""
    src, dst = Path(src), Path(dst)
    m = load(token) if ENABLED else None
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    from . import usmarket, uspick
    usmarket.attach(dst)                                # 간밤 미국 테마(us 브랜치). 받지 못하면 그냥 넘어감
    uspick.attach(dst)                                  # 미국 종목 추천(uspick 브랜치)
    if not ENABLED:
        print("자료 잠금이 꺼져 있어 그대로 올립니다.")
        return False
    if m is None:
        print("사람 목록이 아직 없어 자료를 잠그지 않고 올립니다. 텔레그램 봇에게 /내링크 를 보내면 잠금이 켜집니다.")
        return False
    k = os.urandom(32)
    (dst / "x").mkdir(exist_ok=True)
    for n in LOCKED:
        f = dst / n
        if f.exists():
            (dst / "x" / (n[:-5] + ".bin")).write_bytes(seal(k, gzip.compress(f.read_bytes(), 6, mtime=0)))
            f.unlink()
    v = json.loads((src / "version.json").read_text(encoding="utf-8")).get("v") if (src / "version.json").exists() else None
    (dst / "keys.json").write_text(json.dumps(dict(v=v, k=wrap(k, codes(m), token))), encoding="utf-8")
    print(f"자료를 잠갔습니다(열 수 있는 사람 {len(codes(m))}명).")              # 이름·코드는 기록에 남기지 않음
    return True


def branch(pub: Path, out: Path) -> None:
    """공개용 폴더에서 data 브랜치에 둘 자료만 옮깁니다(잠갔으면 잠근 것, 아니면 평문)."""
    pub, out = Path(pub), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for n in LOCKED + PLAIN + ("keys.json",):
        if (pub / n).exists():
            shutil.copy(pub / n, out / n)
    if (pub / "x").is_dir():
        shutil.copytree(pub / "x", out / "x", dirs_exist_ok=True)


def unpack(src: Path, dst: Path, token: str | None = None, code: str | None = None) -> bool:
    """data 브랜치의 잠근 자료를 평문 json으로 풉니다(아침 알림·텔레그램 재전송·사본 동기화용)."""
    src, dst = Path(src), Path(dst)
    if not (src / "keys.json").exists():
        return False
    k = content_key(json.loads((src / "keys.json").read_text(encoding="utf-8")), token, code)
    dst.mkdir(parents=True, exist_ok=True)
    for n in LOCKED:
        b = src / "x" / (n[:-5] + ".bin")
        if b.exists():
            (dst / n).write_bytes(gzip.decompress(unseal(k, b.read_bytes())))
    return True


def rekey(data: Path, site: Path, pub: Path, token: str | None = None) -> bool:
    """지금 올라가 있는 자료는 그대로 두고 열쇠(keys.json)만 지금 사람 목록으로 다시 만들어 공개용 폴더를 꾸립니다."""
    data, site, pub = Path(data), Path(site), Path(pub)
    if not ENABLED:
        print("자료 잠금이 꺼져 있습니다.")
        return False
    m = load(token)
    if m is None or not (data / "keys.json").exists():
        print("잠근 자료가 아직 없어 열쇠를 다시 만들지 않습니다.")
        return False
    keys = json.loads((data / "keys.json").read_text(encoding="utf-8"))
    keys["k"] = wrap(content_key(keys, token), codes(m), token)
    (data / "keys.json").write_text(json.dumps(keys), encoding="utf-8")
    shutil.rmtree(pub, ignore_errors=True)
    shutil.copytree(site, pub, ignore=shutil.ignore_patterns(*LOCKED, "keys.json", "x"))
    branch(data, pub)
    for n in LOCKED:                                    # 혹시 평문이 섞이지 않게
        (pub / n).unlink(missing_ok=True)
    h = stamp(pub)                                      # 폰에 설치한 앱이 새 화면을 알아보도록 스캔 때와 같은 지문
    if h and (pub / "version.json").exists():
        ver = json.loads((pub / "version.json").read_text(encoding="utf-8"))
        ver["a"] = h
        for f in (pub / "version.json", data / "version.json"):
            f.write_text(json.dumps(ver), encoding="utf-8")
    print(f"열쇠를 다시 만들었습니다(열 수 있는 사람 {len(codes(m))}명).")
    return True


def stamp(site: Path) -> str:
    """export.stamp와 같은 방식으로 index.html의 지문(APPV)을 적습니다(무거운 모듈 없이 쓰려고 따로 둠)."""
    f = Path(site) / "index.html"
    if not f.exists():
        return ""
    base = re.sub(r"const APPV='[^']*'", "const APPV=''", f.read_text(encoding="utf-8"), count=1)
    if "const APPV=''" not in base:
        return ""
    h = hashlib.sha256(base.encode()).hexdigest()[:12]
    f.write_text(base.replace("const APPV=''", f"const APPV='{h}'", 1), encoding="utf-8")
    return h


# ---------- 텔레그램 명령 ----------

HELP = ("👥 <b>무료 사용자 관리</b>\n"
        "<b>/추가 이름</b> : 그 사람 전용 링크 만들기\n"
        "<b>/차단 이름</b> : 다음 갱신부터 못 쓰게 하기\n"
        "<b>/해제 이름</b> : 차단 풀기(같은 링크)\n"
        "<b>/새링크 이름</b> : 링크가 퍼졌을 때 새 링크로 바꾸기(예전 링크는 막힘)\n"
        "<b>/사람들</b> : 지금 목록\n"
        "<b>/내링크</b> : 내 관리자 링크")
CMD = re.compile(r"^/(추가|차단|해제|새링크|사람들|내링크|사용자)(?:\s+(.+))?$", re.S)


def command(text: str, say, token: str | None = None, site: str | None = None) -> bool | None:
    """관리 명령이면 처리하고 사람 목록이 바뀌었는지(True/False)를 돌려줍니다. 관리 명령이 아니면 None."""
    g = CMD.match(text.strip())
    if not g:
        return None
    cmd, name = g[1], (g[2] or "").strip()
    esc = html.escape
    m, fresh = load(token), False
    if m is None:
        m, fresh = start(token), True
        say(welcome(m, site))
    today = datetime.now(KST).strftime("%Y-%m-%d")
    if cmd == "사용자":
        say(HELP)
        return fresh
    if cmd == "내링크":
        if not fresh:
            say(f"🔑 <b>내 관리자 링크</b>\n{link(m['owner'], site)}\n\n남에게 보내지 마세요. 폰을 바꾸면 이 링크를 다시 열면 됩니다.")
        return fresh
    if cmd == "사람들":
        rows = [f"{'🟢' if p.get('on') else '⛔'} <b>{esc(p['name'])}</b> · {p['added'][5:].replace('-', '/')}부터" + ("" if p.get("on") else f" · {p.get('off', '')[5:].replace('-', '/')} 차단")
                for p in m["people"]]
        say("👥 <b>무료 사용자</b>\n" + ("\n".join(rows) if rows else "아직 없습니다. <b>/추가 이름</b> 으로 만들 수 있습니다."))
        return fresh
    if not NAME.match(name):
        say("이름을 함께 보내 주세요. 한글·영문·숫자로 20자까지 됩니다. 예: <b>/추가 철수</b>")
        return fresh
    p = find(m, name)
    if cmd == "추가":
        if p:
            say(f"<b>{esc(name)}</b> 님은 이미 있습니다. 링크가 필요하면 <b>/새링크 {esc(name)}</b>, 차단을 풀려면 <b>/해제 {esc(name)}</b>.")
            return fresh
        p = dict(name=name, code=new_code(), on=True, added=today)
        m["people"].append(p)
        save(m, token)
        say(f"✅ <b>{esc(name)}</b> 님 전용 링크\n{link(p['code'], site)}\n\n이 링크를 {esc(name)} 님께만 보내 주세요. 한 번 열면 앱에 저장되어 그다음부터는 그냥 열립니다. "
            "링크를 남에게 넘기면 그 사람도 쓸 수 있으니, 그럴 땐 <b>/새링크</b> 로 바꾸면 됩니다.\n텔레그램 채널 초대는 따로 해 주세요.")
        return True
    if not p:
        say(f"<b>{esc(name)}</b> 님이 목록에 없습니다. <b>/사람들</b> 로 이름을 확인해 주세요.")
        return fresh
    if cmd == "차단":
        if not p.get("on"):
            say(f"<b>{esc(name)}</b> 님은 이미 차단되어 있습니다.")
            return fresh
        p.update(on=False, off=today)
        save(m, token)
        say(f"⛔ <b>{esc(name)}</b> 님을 차단했습니다. 이미 받아 둔 자료까지만 보이고, 다음 갱신부터는 새 자료가 열리지 않습니다.\n텔레그램 채널에 있다면 채널에서도 내보내 주세요.")
        return True
    if cmd == "해제":
        if p.get("on"):
            say(f"<b>{esc(name)}</b> 님은 차단되어 있지 않습니다.")
            return fresh
        p.update(on=True)
        p.pop("off", None)
        save(m, token)
        say(f"🟢 <b>{esc(name)}</b> 님 차단을 풀었습니다. 예전 링크 그대로 다시 열립니다.")
        return True
    p.update(code=new_code(), on=True)                      # 새링크
    p.pop("off", None)
    save(m, token)
    say(f"🔁 <b>{esc(name)}</b> 님 새 링크\n{link(p['code'], site)}\n\n예전 링크는 다음 갱신부터 열리지 않습니다. {esc(name)} 님은 새 링크를 한 번 열면 됩니다.")
    return True


def welcome(m: dict, site: str | None = None) -> str:
    return (f"🔐 <b>무료 사용자 관리를 켰습니다</b>\n\n<b>내 관리자 링크</b>\n{link(m['owner'], site)}\n\n"
            "폰에서 이 링크를 한 번 열어 주세요. 다음 스캔부터 자료가 잠겨, 전용 링크를 받은 사람만 열 수 있습니다. 이 링크는 남에게 보내지 마세요.\n\n" + HELP)


def _out(k: str, v: str) -> None:
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"{k}={v}\n")


def main(argv: list[str]) -> int:
    cmd, *a = argv
    if cmd == "pack":
        _out("locked", "1" if pack(Path(a[0]), Path(a[1])) else "0")
    elif cmd == "branch":
        branch(Path(a[0]), Path(a[1]))
    elif cmd == "unpack":
        print("잠근 자료를 풀었습니다." if unpack(Path(a[0]), Path(a[1])) else "잠근 자료가 없어 그대로 씁니다.")
    elif cmd == "rekey":
        _out("ok", "1" if rekey(Path(a[0]), Path(a[1]), Path(a[2])) else "0")
    else:
        print("pack | branch | unpack | rekey")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
