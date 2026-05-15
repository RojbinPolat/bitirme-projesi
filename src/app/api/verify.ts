import { postJson } from "../lib/http";
import type { VerifyRequest, VerifyResponse } from "../types/verify";

const DEFAULT_VERIFY_ENDPOINT = "/api/verify";

export async function verify(
  req: VerifyRequest,
  opts?: { endpoint?: string; signal?: AbortSignal },
): Promise<VerifyResponse> {
  const endpoint = opts?.endpoint ?? DEFAULT_VERIFY_ENDPOINT;
  try {
    return await postJson<VerifyResponse>(endpoint, req, { signal: opts?.signal });
  } catch (e) {
    const message =
      typeof e === "object" && e !== null && "message" in e
        ? String((e as { message?: unknown }).message)
        : "Request failed";

    return {
      ok: false,
      error: "network_or_server_error",
      message,
    };
  }
}

