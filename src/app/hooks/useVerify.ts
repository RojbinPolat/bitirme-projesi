import { useCallback, useMemo, useRef, useState } from "react";
import { verify } from "../api/verify";
import type { VerifyRequest, VerifyResponse } from "../types/verify";

export function useVerify() {
  const [data, setData] = useState<VerifyResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(async (req: VerifyRequest) => {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;

    setIsLoading(true);
    setError(null);
    setData(null);

    const res = await verify(req, { signal: ac.signal });
    setData(res);
    if (!res.ok) setError(res.message ?? res.error);
    setIsLoading(false);
    return res;
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setData(null);
    setIsLoading(false);
    setError(null);
  }, []);

  const state = useMemo(
    () => ({ data, isLoading, error }),
    [data, isLoading, error],
  );

  return { ...state, run, reset };
}

