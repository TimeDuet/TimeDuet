export default { fetch() { return new Response("TimeDuet 평가가 종료되었습니다.", { status: 410, headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store" } }); } };
