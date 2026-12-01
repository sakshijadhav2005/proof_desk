export type Receipt = {
  action: string;
  outcome: string;
  reasons: string[];
  clauses: string[];
  order_ref: string | null;
  payment_ref: string | null;
  amount_paise: number | null;
  ref: string | null;
  limits_version: string;
};

export type Message = {
  id: number;
  role: "customer" | "agent" | "staff";
  body: string;
  receipts: Receipt[];
  created_at: string;
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function api<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined || body instanceof FormData ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "The server cannot be reached. Check your connection and try again.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new ApiError(response.status, data.error ?? "Something in the form is not valid. Check it and try again.");
  }
  return data as T;
}

export const rupees = (paise: number | null) =>
  paise === null
    ? ""
    : new Intl.NumberFormat("en-IN", {
        style: "currency",
        currency: "INR",
        minimumFractionDigits: paise % 100 ? 2 : 0,
        maximumFractionDigits: 2,
      }).format(paise / 100);

export const words = (key: string) => key.replaceAll("_", " ");

export const message = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong. Try again.");
