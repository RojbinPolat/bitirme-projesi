export type HttpError = {
  status: number;
  message: string;
  bodyText?: string;
};

async function readBodyTextSafe(res: Response): Promise<string | undefined> {
  try {
    return await res.text();
  } catch {
    return undefined;
  }
}

export async function postJson<TResponse>(
  url: string,
  body: unknown,
  init?: Omit<RequestInit, "method" | "body">,
): Promise<TResponse> {
  const res = await fetch(url, {
    ...init,
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const bodyText = await readBodyTextSafe(res);
    const err: HttpError = {
      status: res.status,
      message: `HTTP ${res.status} ${res.statusText}`,
      bodyText,
    };
    throw err;
  }

  return (await res.json()) as TResponse;
}

